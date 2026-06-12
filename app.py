import streamlit as st
import numpy as np
import random
import matplotlib.pyplot as plt

from model.utils import load_data
from model.train import build_model

st.set_page_config(
    page_title="CNN Digit Recognition",
    layout="wide"
)

st.title(
    "✍️ Handwritten Digit Recognition using CNN"
)

with st.spinner(
    "Loading MNIST Dataset..."
):

    X_train, X_test, y_train, y_test = load_data()

with st.spinner(
    "Training CNN Model..."
):

    model = build_model()

    model.fit(
        X_train,
        y_train,
        epochs=2,
        batch_size=128,
        verbose=0
    )

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

st.subheader(
    "Model Accuracy"
)

st.success(
    f"{accuracy:.4f}"
)

st.subheader(
    "Random MNIST Digit Prediction"
)

if st.button(
    "Generate Random Digit"
):

    idx = random.randint(
        0,
        len(X_test) - 1
    )

    sample = X_test[idx]

    actual_digit = y_test[idx]

    prediction = model.predict(
        sample.reshape(
            1,
            28,
            28,
            1
        ),
        verbose=0
    )

    predicted_digit = np.argmax(
        prediction
    )

    fig, ax = plt.subplots(
        figsize=(4,4)
    )

    ax.imshow(
        sample.reshape(
            28,
            28
        ),
        cmap="gray"
    )

    ax.axis(
        "off"
    )

    st.pyplot(
        fig
    )

    st.info(
        f"Actual Digit: {actual_digit}"
    )

    st.success(
        f"Predicted Digit: {predicted_digit}"
    )

st.subheader(
    "CNN Architecture"
)

st.write(
    "Input Layer → Convolution Layer → Pooling Layer → Convolution Layer → Pooling Layer → Flatten Layer → Dense Layer → Output Layer"
)

st.subheader(
    "About CNN"
)

st.write(
    "CNNs are deep learning models specially designed for image processing."
)

st.write(
    "Convolution layers automatically learn image features such as edges, shapes, and patterns."
)

st.write(
    "The MNIST dataset contains 70,000 handwritten digit images from 0 to 9."
)