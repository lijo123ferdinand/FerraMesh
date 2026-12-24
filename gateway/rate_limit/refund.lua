-- Give back tokens that were pre-deducted but not used.
--
-- Separate from token_bucket.lua so the consume path (and its refill=0 guard
-- and sentinel) is untouched. There is no division here, so refill=0 is safe.
--
-- KEYS[1]   bucket key
-- ARGV[1]   capacity
-- ARGV[2]   refill_tokens_per_sec
-- ARGV[3]   amount to return
-- ARGV[4]   now_ms
-- ARGV[5]   idle_ttl_sec
--
-- Returns the token count after the refund.

local key            = KEYS[1]
local capacity       = tonumber(ARGV[1])
local refill_per_sec = tonumber(ARGV[2])
local amount         = tonumber(ARGV[3])
local now_ms         = tonumber(ARGV[4])

local data = redis.call('HMGET', key, 'tokens', 'last_refill_ms')
local tokens         = tonumber(data[1])
local last_refill_ms = tonumber(data[2])

-- No bucket means it was evicted, and a fresh one starts full already.
if tokens == nil or last_refill_ms == nil then
    return tostring(capacity)
end

local elapsed_ms = math.max(0, now_ms - last_refill_ms)
tokens = math.min(capacity, tokens + elapsed_ms * refill_per_sec / 1000 + amount)

-- max(): a pod with a slow clock must not rewind and re-grant refill time.
redis.call('HSET', key, 'tokens', tokens, 'last_refill_ms', math.max(now_ms, last_refill_ms))
redis.call('EXPIRE', key, ARGV[5])

return tostring(tokens)
