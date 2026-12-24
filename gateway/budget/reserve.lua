-- Atomically reserve a worst-case cost against every budget window.
--
-- Why one script for all windows: a request must fit the daily AND monthly
-- budget. Checking them in separate round-trips would leave a hold on one
-- window when the other rejects, and would let two pods both pass a check.
--
-- KEYS[1]            settled-marker key for this reservation
-- KEYS[2 + 3i]       window hash   {spent, reserved}
-- KEYS[3 + 3i]       window holds  rid -> micro-USD
-- KEYS[4 + 3i]       window expiry zset (score = expiry ms, member = rid)
-- ARGV[1]            now_ms (client clock, same choice as token_bucket.lua)
-- ARGV[2]            reservation id; "" means peek (sweep and report only)
-- ARGV[3]            amount in micro-USD
-- ARGV[4]            reservation expiry, ms
-- ARGV[5 + 2i]       window limit in micro-USD, -1 = unlimited
-- ARGV[6 + 2i]       window key EXPIREAT, seconds
--
-- Returns { 1 } on success, { 0, window_index, limit, spent, reserved } on
-- rejection, or { 2, spent, reserved, spent, reserved, ... } for a peek.

local now_ms     = tonumber(ARGV[1])
local rid        = ARGV[2]
local amount     = tonumber(ARGV[3])
local expires_ms = ARGV[4]
local windows    = (#KEYS - 1) / 3

-- A retried command (lost reply) must not hold the money twice.
if rid ~= '' and redis.call('HEXISTS', KEYS[3], rid) == 1 then
    return { 1 }
end

-- Already settled or released: the caller gave up (timed out) and undid this
-- reservation before the command got here. Holding now would strand the money.
if rid ~= '' and redis.call('EXISTS', KEYS[1]) == 1 then
    return { 1 }
end

local state = {}
for i = 0, windows - 1 do
    local hash, holds, expiry = KEYS[2 + 3 * i], KEYS[3 + 3 * i], KEYS[4 + 3 * i]

    -- Return abandoned holds (dead pod) to the budget. Bounded per call so one
    -- backlog cannot stall Redis; anything left over stays counted, which errs
    -- on the side of not overspending.
    local dead = redis.call('ZRANGEBYSCORE', expiry, '-inf', now_ms, 'LIMIT', 0, 500)
    for _, old in ipairs(dead) do
        local held = tonumber(redis.call('HGET', holds, old))
        if held and held > 0 then
            redis.call('HINCRBY', hash, 'reserved', -held)
        end
        redis.call('HDEL', holds, old)
        redis.call('ZREM', expiry, old)
    end

    local spent    = tonumber(redis.call('HGET', hash, 'spent')) or 0
    local reserved = tonumber(redis.call('HGET', hash, 'reserved')) or 0
    state[#state + 1] = spent
    state[#state + 1] = reserved

    local limit = tonumber(ARGV[5 + 2 * i])
    if rid ~= '' and limit >= 0 and spent + reserved + amount > limit then
        return { 0, i, limit, spent, reserved }
    end
end

if rid == '' then
    return { 2, unpack(state) }
end

-- Every window passed, so write all holds.
for i = 0, windows - 1 do
    local hash, holds, expiry = KEYS[2 + 3 * i], KEYS[3 + 3 * i], KEYS[4 + 3 * i]
    redis.call('HINCRBY', hash, 'reserved', ARGV[3])
    redis.call('HSET', holds, rid, ARGV[3])
    redis.call('ZADD', expiry, expires_ms, rid)
    for _, key in ipairs({ hash, holds, expiry }) do
        redis.call('EXPIREAT', key, ARGV[6 + 2 * i])
    end
end

return { 1 }
