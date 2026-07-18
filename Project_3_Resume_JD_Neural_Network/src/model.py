import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Bidirectional,
    Concatenate,
    Dense,
    Dropout,
    Embedding,
    GlobalMaxPooling1D,
    Input,
    LSTM,
    Lambda,
    Multiply,
)
from tensorflow.keras.optimizers import Adam


def build_siamese_bilstm_model(vectorizer, vocab_size, embed_dim=128):
    resume_input = Input(shape=(), dtype=tf.string, name="resume_text")
    jd_input = Input(shape=(), dtype=tf.string, name="job_description")

    embedding = Embedding(vocab_size, embed_dim, mask_zero=True, name="shared_embedding")
    bilstm = Bidirectional(LSTM(64, return_sequences=True), name="shared_bilstm")
    pool = GlobalMaxPooling1D(name="global_max_pool")

    def encode(text_input):
        x = vectorizer(text_input)
        x = embedding(x)
        x = bilstm(x)
        return pool(x)

    u = encode(resume_input)
    v = encode(jd_input)
    abs_diff = Lambda(lambda tensors: tf.abs(tensors[0] - tensors[1]), name="abs_difference")([u, v])
    product = Multiply(name="elementwise_product")([u, v])
    features = Concatenate(name="comparison_features")([u, v, abs_diff, product])

    x = Dense(128, activation="relu")(features)
    x = Dropout(0.3)(x)
    x = Dense(64, activation="relu")(x)
    output = Dense(3, activation="softmax", name="match_class")(x)

    model = Model([resume_input, jd_input], output)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
