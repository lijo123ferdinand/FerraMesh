-- Atomic token-bucket consume.
--
-- Why a Lua script (and not a Python read-modify-write):
--   Two gateway pods each reading "bucket has 100", each subtracting 60, would
--   both succeed, leaving the bucket at -20 — i.e. we'd serve 120 tokens against
--   a 100-token limit. Inside Redis, Lua execution is atomic across all
--   connections, so the read + math + write is one indivisible step.
--
-- KEYS[1]   bucket key (one per api_key)
-- ARGV[1]   capacity                  (max tokens)
-- ARGV[2]   refill_tokens_per_sec
-- ARGV[3]   cost                      (tokens to consume right now)
-- ARGV[4]   now_ms                    (client-supplied wall clock, ms)
-- ARGV[5]   idle_ttl_sec              (key expires this long after last touch)
--
-- Returns: { allowed (0|1), tokens_remaining, retry_after_ms }
--
-- Note on time: we accept now_ms from the client rather than calling
-- redis.call('TIME') so the script is trivially testable with fakeredis,
-- which doesn't reliably implement TIME. In production, clocks across
-- gateway pods are kept in sync by NTP — the small skew is < 1s and a
-- token bucket tolerates that. Switching to TIME is a 2-line change
-- (see comment in token_bucket.py).

local key                  = KEYS[1]
local capacity             = tonumber(ARGV[1])
local refill_per_sec       = tonumber(ARGV[2])
local cost                 = tonumber(ARGV[3])
local now_ms               = tonumber(ARGV[4])
local idle_ttl_sec         = tonumber(ARGV[5])

local data = redis.call('HMGET', key, 'tokens', 'last_refill_ms')
local tokens          = tonumber(data[1])
local last_refill_ms  = tonumber(data[2])

-- First touch: start with a full bucket so a new client isn't penalized.
if tokens == nil or last_refill_ms == nil then
    tokens = capacity
    last_refill_ms = now_ms
end

-- Refill since last touch. Capped at capacity.
local elapsed_ms = math.max(0, now_ms - last_refill_ms)
local refilled = elapsed_ms * refill_per_sec / 1000
tokens = math.min(capacity, tokens + refilled)

local allowed = 0
local retry_after_ms = 0
if tokens >= cost then
    tokens = tokens - cost
    allowed = 1
else
    local deficit = cost - tokens
    if refill_per_sec > 0 then
        -- How long until we'd have enough to admit this request?
        retry_after_ms = math.ceil((deficit / refill_per_sec) * 1000)
    else
        -- No refill configured: the bucket will never recover on its own.
        -- Return a sentinel (1 day) so clients back way off rather than
        -- treating Retry-After as "0" and immediately retrying.
        retry_after_ms = 86400000
    end
end

redis.call('HSET', key, 'tokens', tokens, 'last_refill_ms', now_ms)
redis.call('EXPIRE', key, idle_ttl_sec)

return { allowed, tokens, retry_after_ms }
