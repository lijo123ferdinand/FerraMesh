-- Heartbeat: push back the expiry of a live reservation so a long stream is
-- not mistaken for a dead pod. A hold that was already swept is NOT re-added,
-- because its headroom may have been given to another request.
--
-- KEYS      window expiry zsets
-- ARGV[1]   reservation id
-- ARGV[2]   new expiry, ms

for _, expiry in ipairs(KEYS) do
    redis.call('ZADD', expiry, 'XX', ARGV[2], ARGV[1])
end
return 1
