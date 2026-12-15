#!/bin/sh
set -eu
umask 077
: "${DOCMIND_REDIS_PASSWORD:?Initialize the local Redis password first}"
mkdir -p /run/redis
password_hash=$(printf '%s' "$DOCMIND_REDIS_PASSWORD" | sha256sum | cut -d ' ' -f 1)
# Passwords never enter the mounted configuration or the persistent data directory.
# A dedicated broker instance permits all keys because Kombu EXISTS bypasses its prefix.
printf 'user default off\nuser docmind_broker on #%s ~* resetchannels -@all +ping +hello +select +quit +client|setinfo +client|setname +client|id +get +set +del +exists +expire +pexpire +ttl +pttl +lpush +rpush +lpop +rpop +brpop +llen +hset +hget +hdel +hgetall +sadd +srem +smembers +zadd +zrem +zrevrangebyscore +zrange +zrangebyscore +zremrangebyscore +multi +exec +discard +watch +unwatch +eval +evalsha +script|load +script|exists\n' "$password_hash" > /run/redis/users.acl
unset password_hash DOCMIND_REDIS_PASSWORD
chown -R redis:redis /run/redis
chmod 700 /run/redis
chmod 600 /run/redis/users.acl
exec /usr/local/bin/docker-entrypoint.sh redis-server /usr/local/etc/redis/redis.conf
