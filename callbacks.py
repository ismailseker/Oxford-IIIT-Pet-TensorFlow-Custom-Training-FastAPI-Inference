
import tensorflow as tf


def make_checkpoint_manager(model, optimizer, checkpoint_dir='checkpoints'):
    ckpt = tf.train.Checkpoint(step=tf.Variable(1), optimizer=optimizer, model=model)
    manager = tf.train.CheckpointManager(ckpt, checkpoint_dir, max_to_keep=3)
    return ckpt, manager


class CustomSaver(tf.keras.callbacks.Callback):
    def __init__(self, save_path='saved_models/best_model'):
        super().__init__()
        self.save_path = save_path
        self.best = -1

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        acc = logs.get('val_accuracy') or logs.get('val_acc')

        if acc is not None and acc > self.best:
            self.best = acc
            self.model.save(self.save_path, include_optimizer=False)
            print(
                f"\nYeni en iyi model kaydedildi: {self.save_path} "
                f"(val_acc={acc:.4f})"
            )
