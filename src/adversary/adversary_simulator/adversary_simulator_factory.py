from .adversary_simulator_training import TrainingAdversarySimulator
from .adversary_simulator_reconstruction import ReconstructionAdversarySimulator
from .adversary_simulator_base import SimulatorMode


def build_adversary_simulator(
    *,
    adversary,
    world,
    resource_amount,
    vomm,
    selection_mode: SimulatorMode = SimulatorMode.TRAINING,
    **kwargs,
):
    """
    Factory for constructing the correct AdversarySimulator implementation.

    Args:
        adversary: AdversaryDTO
        world: CDAWorld
        resource_amount: float
        vomm: AttackFlowVOMM
        selection_mode: SimulatorMode
        **kwargs: passed through to simulator constructor

    Returns:
        BaseAdversarySimulator subclass instance
    """

    if selection_mode == SimulatorMode.RECONSTRUCTION:
        return ReconstructionAdversarySimulator(
            adversary=adversary,
            world=world,
            resource_amount=resource_amount,
            vomm=vomm,
            **kwargs,
        )

    return TrainingAdversarySimulator(
        adversary=adversary,
        world=world,
        resource_amount=resource_amount,
        vomm=vomm,
        **kwargs,
    )