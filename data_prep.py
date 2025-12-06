
import tensorflow as tf
import tensorflow_datasets as tfds
import json

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE


def load_datasets(split_train="train[:80%]", split_val="train[80%:]", with_info=True):
    (ds_train, ds_val), ds_info = tfds.load(
        'oxford_iiit_pet:3.*.*',
        split=[split_train, split_val],
        with_info=True,
        shuffle_files=True,
        as_supervised=False,
    )
    return ds_train, ds_val, ds_info


def extract_label_names(ds_info):
    
    try:
        names = ds_info.features['label'].names
    except Exception:
        # fallback: numeric names
        names = [str(i) for i in range(ds_info.features['label'].num_classes)]
    return names


def preprocess_sample(sample):
    
    image = tf.image.convert_image_dtype(sample['image'], tf.float32)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    label = tf.cast(sample['label'], tf.int32)
    return image, label



@tf.function
def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.1)
    image = tf.image.random_contrast(image, 0.9, 1.1)

    return image, label


def prepare_dataset(ds, training=True):
    ds = ds.map(preprocess_sample, num_parallel_calls=AUTOTUNE)

    if training:
        ds = ds.cache()
        ds = ds.shuffle(1024)
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(AUTOTUNE)
    return ds


if __name__ == '__main__':

    ds_train, ds_val, ds_info = load_datasets()
    label_names = extract_label_names(ds_info)

    # label isimlerini kaydet
    with open('labels.json', 'w') as f:
        json.dump(label_names, f, ensure_ascii=False)

    train_ds = prepare_dataset(ds_train, training=True)
    val_ds = prepare_dataset(ds_val, training=False)

    print('Hazır: train/val dataset oluşturuldu. label sayısı =', len(label_names))
