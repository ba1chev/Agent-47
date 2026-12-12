from src.context.context_failure.context_failure_policy.context_failure_policy_base import ContextFailurePolicyBase


class ContextOperationManager:
    """Runs the operations that the context failure policies need.
    It receives the policies collected by the failure manager from the context config.
    For each policy it decides which operations to run and builds them through the operation factory.
    Keeping this here means the failure side only decides what to handle, while this side decides how.
    It has no logic yet because no operations exist so far."""

    @staticmethod
    def manage(policies: list[ContextFailurePolicyBase]) -> bool:
        raise NotImplementedError("Context operations are not implemented yet")
