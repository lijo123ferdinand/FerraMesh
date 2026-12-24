-- Replace a reservation with the actual cost. Release is settle with cost 0.
--
-- Idempotent through a per-reservation marker: retries, and a settle racing a
-- release, apply exactly once (first writer wins).
--
-- A settle for an already-expired reservation still records the spend: the
-- upstream call happened and will be billed even though the hold was returned.
--
-- KEYS[1]            settled-marker key
-- KEYS[2 + 3i ..]    window hash, holds, expiry zset (see reserve.lua)
-- ARGV[1]            reservation id
-- ARGV[2]            actual cost in micro-USD
-- ARGV[3]            marker TTL, seconds
-- ARGV[4 + i]        window key EXPIREAT, seconds
--
-- Returns 1 if applied, 0 if this reservation was already settled or released.

if not redis.call('SET', KEYS[1], '1', 'NX', 'EX', ARGV[3]) then
    return 0
end

local rid    = ARGV[1]
local actual = tonumber(ARGV[2])

for i = 0, (#KEYS - 1) / 3 - 1 do
    local hash, holds, expiry = KEYS[2 + 3 * i], KEYS[3 + 3 * i], KEYS[4 + 3 * i]
    local held = tonumber(redis.call('HGET', holds, rid))
    if held and held > 0 then
        redis.call('HINCRBY', hash, 'reserved', -held)
    end
    redis.call('HDEL', holds, rid)
    redis.call('ZREM', expiry, rid)
    if actual > 0 then
        redis.call('HINCRBY', hash, 'spent', ARGV[2])
        redis.call('EXPIREAT', hash, ARGV[4 + i])
    end
end

return 1
