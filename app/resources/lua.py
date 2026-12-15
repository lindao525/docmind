"""All scripts validate every argument, key type and stored state before writing.

Lua atomicity does not roll back writes on runtime errors. Keep the validation
phase separate, use only bounded safe integers, and pass every key explicitly.
"""

COMMON = r"""
local MAX = 9007199254740991
local function integer(v, low, high)
  local n = tonumber(v)
  if not n or n ~= math.floor(n) or n < low or n > high then return nil end
  return n
end
local function kind(k)
  local t = redis.call('TYPE', k)
  return t.ok
end
local function nowms()
  local t = redis.call('TIME')
  return tonumber(t[1])*1000 + math.floor(tonumber(t[2])/1000)
end
local function owner(v)
  return type(v) == 'string' and #v == 32 and not string.find(v, '[^0-9a-f]')
end
local function validz(k)
  local t = kind(k)
  if t ~= 'none' and t ~= 'zset' then return false end
  if t == 'none' then return true end
  if redis.call('PTTL', k) <= 0 then return false end
  if redis.call('ZCARD', k) > 10000 then return false end
  local items = redis.call('ZRANGE', k, 0, -1, 'WITHSCORES')
  for i=1,#items,2 do
    if not owner(items[i]) or not integer(items[i+1], 1, MAX) then return false end
  end
  return true
end
"""

ACQUIRE = (
    COMMON
    + r"""
if #KEYS ~= 6 or #ARGV ~= 9 then return {'corrupt', 0} end
local period = integer(ARGV[1], 1, 86400000)
local lease = integer(ARGV[2], 1, 3600000)
if not period or not lease or not owner(ARGV[3]) then return {'corrupt', 0} end
local now = nowms()
local buckets = {}
local rates = {}
local caps = {}
local ratewait = 0
local capwait = 0
for i=1,3 do
  rates[i] = integer(ARGV[3+i], 1, 1000000)
  caps[i] = integer(ARGV[6+i], 1, 10000)
  if not rates[i] or not caps[i] then return {'corrupt', 0} end
  local t = kind(KEYS[i])
  if t ~= 'none' and t ~= 'hash' then return {'corrupt', 0} end
  local maxcredit = rates[i]*period
  local credit = maxcredit
  local ts = now
  if t == 'hash' then
    if redis.call('PTTL', KEYS[i]) <= 0 then return {'corrupt', 0} end
    if redis.call('HLEN', KEYS[i]) ~= 2 then return {'corrupt', 0} end
    if redis.call('HSTRLEN', KEYS[i], 'credit') > 16 or
       redis.call('HSTRLEN', KEYS[i], 'ts') > 16 then return {'corrupt', 0} end
    credit = integer(redis.call('HGET', KEYS[i], 'credit'), 0, maxcredit)
    ts = integer(redis.call('HGET', KEYS[i], 'ts'), 1, MAX)
    if not credit or not ts then return {'corrupt', 0} end
    -- Clock rollback cannot create credit. All intermediate products <= 8.64e13.
    local elapsed = math.min(math.max(0, now-ts), period)
    credit = math.min(maxcredit, credit + elapsed*rates[i])
    ts = math.max(ts, now)
  end
  buckets[i] = {credit, ts}
  if credit < period then
    ratewait = math.max(ratewait, math.ceil((period-credit)/rates[i]))
  end
  if not validz(KEYS[i+3]) then return {'corrupt', 0} end
  if redis.call('ZSCORE', KEYS[i+3], ARGV[3]) then return {'corrupt', 0} end
  local count = redis.call('ZCOUNT', KEYS[i+3], '('..now, '+inf')
  if count >= caps[i] then
    local earliest = redis.call('ZRANGEBYSCORE', KEYS[i+3], '('..now, '+inf',
                               'WITHSCORES', 'LIMIT', 0, 1)
    capwait = math.max(capwait, tonumber(earliest[2])-now)
  end
end
if ratewait > 0 then return {'rate', ratewait} end
if capwait > 0 then return {'capacity', capwait} end
for i=1,3 do
  redis.call('HSET', KEYS[i], 'credit', buckets[i][1]-period, 'ts', buckets[i][2])
  redis.call('PEXPIRE', KEYS[i], period*2)
  redis.call('ZREMRANGEBYSCORE', KEYS[i+3], '-inf', now)
  redis.call('ZADD', KEYS[i+3], now+lease, ARGV[3])
  -- A new shorter lease must not shorten another live owner's container TTL.
  local last = redis.call('ZRANGE', KEYS[i+3], -1, -1, 'WITHSCORES')
  redis.call('PEXPIRE', KEYS[i+3], math.max(1, tonumber(last[2])-now+lease))
end
return {'ok', now+lease}
"""
)

LEASE = (
    COMMON
    + r"""
if #KEYS ~= 3 or #ARGV ~= 3 or not owner(ARGV[1]) then return {'corrupt', 0} end
local mode = ARGV[2]
local duration = integer(ARGV[3], 1, 3600000)
if not duration or (mode ~= 'check' and mode ~= 'renew' and mode ~= 'release') then
  return {'corrupt', 0}
end
local now = nowms()
local expires = MAX
local lost = false
for i=1,3 do
  if not validz(KEYS[i]) then return {'corrupt', 0} end
  local score = redis.call('ZSCORE', KEYS[i], ARGV[1])
  if not score or tonumber(score) <= now then lost = true
  else expires = math.min(expires, tonumber(score)) end
end
if mode == 'release' then
  for i=1,3 do redis.call('ZREM', KEYS[i], ARGV[1]) end
  return {'ok', 0}
end
if lost then return {'lost', 0} end
if mode == 'check' then return {'ok', expires} end
for i=1,3 do
  redis.call('ZADD', KEYS[i], now+duration, ARGV[1])
  local last = redis.call('ZRANGE', KEYS[i], -1, -1, 'WITHSCORES')
  redis.call('PEXPIRE', KEYS[i], math.max(1, tonumber(last[2])-now+duration))
end
return {'ok', now+duration}
"""
)

FENCE = (
    COMMON
    + r"""
if #KEYS ~= 2 or #ARGV ~= 4 or not owner(ARGV[2]) then return {'corrupt', 0} end
local mode = ARGV[1]
local duration = integer(ARGV[3], 1, 86400000)
if not duration then return {'corrupt', 0} end
if mode ~= 'lock' and mode ~= 'renew' and mode ~= 'release' and mode ~= 'publish' then
  return {'corrupt', 0}
end
for i=1,2 do
  local t = kind(KEYS[i])
  if t ~= 'none' and t ~= 'string' then return {'corrupt', 0} end
  if t == 'string' and redis.call('PTTL', KEYS[i]) <= 0 then return {'corrupt', 0} end
  if t == 'string' and redis.call('STRLEN', KEYS[i]) > (i == 1 and 32 or 128) then
    return {'corrupt', 0}
  end
end
local current = nil
if kind(KEYS[1]) == 'string' then current = redis.call('GETRANGE', KEYS[1], 0, 31) end
if current and not owner(current) then return {'corrupt', 0} end
local pointer = nil
if kind(KEYS[2]) == 'string' then pointer = redis.call('GETRANGE', KEYS[2], 0, 127) end
if pointer and (#pointer < 1 or #pointer > 128 or string.find(pointer, '[^A-Za-z0-9:_-]')) then
  return {'corrupt', 0}
end
if mode == 'publish' and (#ARGV[4] < 1 or #ARGV[4] > 128 or
                         string.find(ARGV[4], '[^A-Za-z0-9:_-]')) then
  return {'corrupt', 0}
end
if mode == 'lock' then
  if current then return {'lost', 0} end
  redis.call('SET', KEYS[1], ARGV[2], 'PX', duration)
  return {'ok', 1}
end
if current ~= ARGV[2] then return {'lost', 0} end
if mode == 'renew' then redis.call('PEXPIRE', KEYS[1], duration) end
if mode == 'release' then redis.call('DEL', KEYS[1]) end
if mode == 'publish' then redis.call('SET', KEYS[2], ARGV[4], 'PX', duration) end
return {'ok', 1}
"""
)

POINTER = (
    COMMON
    + r"""
if #KEYS ~= 1 or #ARGV ~= 0 then return {'corrupt', 0} end
local t = kind(KEYS[1])
if t == 'none' then return {'missing', 0} end
if t ~= 'string' or redis.call('PTTL', KEYS[1]) <= 0 then return {'corrupt', 0} end
if redis.call('STRLEN', KEYS[1]) > 128 then return {'corrupt', 0} end
local v = redis.call('GETRANGE', KEYS[1], 0, 127)
if #v < 1 or #v > 128 or string.find(v, '[^A-Za-z0-9:_-]') then return {'corrupt', 0} end
return {'ok', v}
"""
)
