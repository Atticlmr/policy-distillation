"""Test syntax and imports for policy-distillation package."""
import pytest
import torch


class TestImports:
    """Test that all modules can be imported correctly."""

    def test_import_model(self):
        """Test model imports."""
        from policy_distillation.model import TeacherModel, StudentModel
        assert TeacherModel is not None
        assert StudentModel is not None

    def test_import_loss(self):
        """Test loss imports."""
        from policy_distillation.loss import LossManager
        assert LossManager is not None

    def test_import_utils(self):
        """Test utils imports."""
        from policy_distillation.utils import MultiSceneReplayBuffer
        assert MultiSceneReplayBuffer is not None

    def test_import_trainer(self):
        """Test trainer imports."""
        from policy_distillation.scripts import MultiTeacherRLTrainer
        assert MultiTeacherRLTrainer is not None

    def test_import_main(self):
        """Test main package imports."""
        from policy_distillation import TeacherModel, StudentModel, LossManager, MultiTeacherRLTrainer
        assert all([TeacherModel, StudentModel, LossManager, MultiTeacherRLTrainer])


class TestLossManager:
    """Test LossManager functionality."""

    def test_set_mse_loss(self):
        """Test setting MSE loss."""
        from policy_distillation.loss import LossManager
        loss_mgr = LossManager()
        loss_mgr.set_loss('mse')
        assert loss_mgr.loss_name == 'mse'

    def test_set_kl_loss(self):
        """Test setting KL loss."""
        from policy_distillation.loss import LossManager
        loss_mgr = LossManager()
        loss_mgr.set_loss('kl')
        assert loss_mgr.loss_name == 'kl'

    def test_compute_loss(self):
        """Test loss computation."""
        from policy_distillation.loss import LossManager
        loss_mgr = LossManager()
        loss_mgr.set_loss('mse')

        s = torch.randn(4, 10)
        t = torch.randn(4, 10)

        loss = loss_mgr.compute(s, t)
        assert isinstance(loss.item(), float)


class TestTrainer:
    """Test Trainer functionality."""

    def test_trainer_init(self):
        """Test trainer initialization."""
        from policy_distillation.scripts import MultiTeacherRLTrainer
        config = {'experiment_name': 'test'}
        trainer = MultiTeacherRLTrainer(config)
        assert trainer.step == 0

    def test_trainer_loss_type(self):
        """Test trainer loss type config."""
        from policy_distillation.scripts import MultiTeacherRLTrainer
        config = {'experiment_name': 'test', 'loss_type': 'kl'}
        trainer = MultiTeacherRLTrainer(config)
        assert trainer.loss_manager.loss_name == 'kl'
