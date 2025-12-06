
import json
import tensorflow as tf

from data_prep import load_datasets, extract_label_names, prepare_dataset
from model import build_model
from callbacks import make_checkpoint_manager


LR = 1e-4
EPOCHS = 5  


def main():
    
    ds_train_raw, ds_val_raw, ds_info = load_datasets()

    label_names = extract_label_names(ds_info)
    num_classes = len(label_names)

    with open('labels.json', 'w', encoding='utf-8') as f:
        json.dump(label_names, f, ensure_ascii=False)

    train_ds = prepare_dataset(ds_train_raw, training=True)
    val_ds = prepare_dataset(ds_val_raw, training=False)

    model = build_model(num_classes=num_classes, base_trainable=False)

    optimizer = tf.keras.optimizers.Adam(LR)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    train_loss = tf.keras.metrics.Mean(name='train_loss')
    train_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='train_accuracy')
    val_loss = tf.keras.metrics.Mean(name='val_loss')
    val_acc = tf.keras.metrics.SparseCategoricalAccuracy(name='val_accuracy')

    ckpt, manager = make_checkpoint_manager(model, optimizer)

    # --- TRAIN STEP (tf.function) ---
    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            loss = loss_fn(labels, logits)

        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        train_loss.update_state(loss)
        train_acc.update_state(labels, logits)

    # --- VAL STEP ---
    @tf.function
    def val_step(images, labels):
        logits = model(images, training=False)
        loss = loss_fn(labels, logits)

        val_loss.update_state(loss)
        val_acc.update_state(labels, logits)

    # --- EPOCH LOOP ---
    for epoch in range(EPOCHS):

        train_loss.reset_states()
        train_acc.reset_states()
        val_loss.reset_states()
        val_acc.reset_states()

        for images, labels in train_ds:
            train_step(images, labels)

        for val_images, val_labels in val_ds:
            val_step(val_images, val_labels)

        # Log yazdır
        print(
            f"Epoch {epoch+1}, "
            f"Loss={train_loss.result():.4f}, Acc={train_acc.result():.4f}, "
            f"Val Loss={val_loss.result():.4f}, Val Acc={val_acc.result():.4f}"
        )

        ckpt.step.assign_add(1)
        save_path = manager.save()
        print("Checkpoint kaydedildi:", save_path)

    model.save('saved_models/final_model', include_optimizer=False)
    print("Final model kaydedildi: saved_models/final_model")


if __name__ == '__main__':
    main()
