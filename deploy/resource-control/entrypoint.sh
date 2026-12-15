#!/bin/sh
set -eu
umask 077
: "${DOCMIND_CONTROL_REDIS_PASSWORD:?Initialize resource control credentials first}"
mkdir -p /run/redis
password_hash=$(printf '%s' "$DOCMIND_CONTROL_REDIS_PASSWORD" | sha256sum | cut -d ' ' -f 1)
printf 'user default off\nuser docmind_control on #%s ~dmcontrol:* ~dmc:* resetchannels -@all +ping +hello +select +quit +client|setinfo +client|setname +client|id +time +get +getrange +strlen +set +del +pexpire +pttl +exists +type +hget +hset +hlen +hstrlen +zadd +zrem +zcard +zcount +zrangebyscore +zrange +zscore +zremrangebyscore +eval +evalsha +script|load +script|exists\n' "$password_hash" > /run/redis/users.acl
unset password_hash DOCMIND_CONTROL_REDIS_PASSWORD
chown -R redis:redis /run/redis /data
chmod 700 /run/redis
chmod 600 /run/redis/users.acl
exec /usr/local/bin/docker-entrypoint.sh redis-server /usr/local/etc/redis/redis.conf
