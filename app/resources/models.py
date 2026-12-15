"""Safe public resource-control errors, with no Redis keys or credentials."""


class ResourceError(Exception):
    status_code = 503
    code = "resource_unavailable"
    message = "共享资源控制暂不可用，请稍后重试。"

    def __init__(self, retry_after: float = 1) -> None:
        self.retry_after = max(0.001, float(retry_after))
        super().__init__(self.message)


class ResourceRateLimited(ResourceError):
    status_code = 429
    code = "resource_rate_limited"
    message = "请求频率超过共享配额，请稍后提交新请求。"


class ResourceCapacityExceeded(ResourceError):
    code = "resource_capacity_exceeded"
    message = "共享处理容量已满，请稍后提交新请求。"


class ResourceUnavailable(ResourceError):
    pass


class ResourceCorrupt(ResourceError):
    code = "resource_state_corrupt"
    message = "共享资源控制状态异常，已停止新的处理。"


class ResourceLeaseLost(ResourceError):
    code = "resource_lease_lost"
    message = "共享资源租约已失效，当前处理已停止。"
