#!/bin/sh
set -eu
umask 077
: "${DOCMIND_ANSWER_CACHE_REDIS_PASSWORD:?Initialize answer cache credentials first}"
mkdir -p /run/redis
password_hash=$(printf '%s' "$DOCMIND_ANSWER_CACHE_REDIS_PASSWORD" | sha256sum | cut -d ' ' -f 1)
printf 'user default off\nuser docmind_cache on #%s ~dmc:* resetchannels -@all +ping +hello +select +quit +client|setinfo +client|setname +client|id +getrange +set +del +exists +pttl\n' "$password_hash" > /run/redis/users.acl
unset password_hash DOCMIND_ANSWER_CACHE_REDIS_PASSWORD
chown -R redis:redis /run/redis /data
chmod 700 /run/redis
chmod 600 /run/redis/users.acl
exec /usr/local/bin/docker-entrypoint.sh redis-server /usr/local/etc/redis/redis.conf
