from pathlib import Path
import json
import hashlib
import hmac
import secrets
from datetime import datetime


import joblib
import numpy as np
import pandas as pd
import streamlit as st
from supabase_db import save_prediction_batch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "cleaned"
IMAGE_MODEL_DIR = ROOT / "image_models"
IMAGE_MODEL_PATH = IMAGE_MODEL_DIR / "medical_image_model.keras"
IMAGE_CLASSES_PATH = IMAGE_MODEL_DIR / "class_names.json"

st.set_page_config(
    page_title="CarePredict | Multi-Disease Prediction",
    page_icon="🩺",
    layout="wide",
)

# Keep these filenames and CSV names aligned with the files in your project.
DATASETS = {
    "Kidney Disease": {
        "model": "Kidney_BestModel.joblib",
        "csv": "kidney_clean.csv",
        "target": "affected",
    },
    "Liver Disease": {
        "model": "Liver_BestModel.joblib",
        "csv": "liver_clean.csv",
        "target": "Dataset",
    },
    "Metabolic Classification": {
        "model": "Metabolic_BestModel.joblib",
        "csv": "dataR2_clean.csv",
        "target": "Classification",
    },
    "Heart Failure Outcome": {
        "model": "HeartFailure_BestModel.joblib",
        "csv": "heart_clean.csv",
        "target": "DEATH_EVENT",
    },
    "Diabetes Readmission": {
        "model": "Diabetes_Threshold_Tuned_Model.joblib",
        "csv": "diabetes_readmission_clean.csv",
        "target": "readmitted",
    },
    "Parkinson's": {
        "model": "Parkinsons_BestModel.joblib",
        "csv": "parkinsons_clean.csv",
        "target": "total_UPDRS",
        "regression": True,
    },
}

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg,#f5f9ff,#eef7f7,#f8fbff); }
    [data-testid="stSidebar"] { background: #10213f; }
    [data-testid="stSidebar"] * { color: #f4f8ff; }
    .hero { padding: 1.5rem; border-radius: 18px; color: white;
            background: linear-gradient(115deg,#10213f,#145b70,#0f9b8e);
            margin-bottom: 1rem; }
    .hero h1 { color: white; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="hero"><h1>🩺 CarePredict</h1>'
    '<p>Multi-disease machine-learning predictions and medical-image model testing</p></div>',
    unsafe_allow_html=True,
)

st.warning(
    "Educational project only—not a medical diagnostic tool. Do not use these "
    "outputs to make treatment decisions. A qualified healthcare professional "
    "must interpret real medical findings."
)


# ----------------------------- Demo authentication -----------------------------

def password_hash(password, salt):
    """Hash a password for this session-only educational demo."""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()


def init_auth_state():
    defaults = {
        "auth_users": {},
        "auth_user": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_auth_page():
    init_auth_state()

    st.markdown("## CarePredict account")
    st.caption("Create a temporary demo account or sign in during this session.")

    mode = st.radio(
        "Account",
        ["Sign in", "Create account"],
        horizontal=True,
        key="auth_mode_radio",
    )

    if mode == "Create account":
        with st.form("create_account_form"):
            username = st.text_input("Username", max_chars=40).strip()
            password = st.text_input("Password", type="password", max_chars=128)
            confirm = st.text_input("Confirm password", type="password", max_chars=128)
            create = st.form_submit_button("Create account", type="primary")

        if create:
            normalized = username.lower()
            if len(username) < 3:
                st.error("Username must contain at least 3 characters.")
            elif len(password) < 8:
                st.error("Use a password with at least 8 characters.")
            elif password != confirm:
                st.error("Passwords do not match.")
            elif normalized in st.session_state["auth_users"]:
                st.error("That username already exists in this session.")
            else:
                salt = secrets.token_hex(16)
                st.session_state["auth_users"][normalized] = {
                    "username": username,
                    "salt": salt,
                    "password_hash": password_hash(password, salt),
                }
                st.success("Account created. Select Sign in to continue.")
    else:
        with st.form("sign_in_form"):
            username = st.text_input("Username", max_chars=40).strip()
            password = st.text_input("Password", type="password", max_chars=128)
            login = st.form_submit_button("Sign in", type="primary")

        if login:
            user = st.session_state["auth_users"].get(username.lower())
            if not user:
                st.error("Account not found in this session. Create an account first.")
            else:
                submitted_hash = password_hash(password, user["salt"])
                if hmac.compare_digest(submitted_hash, user["password_hash"]):
                    st.session_state["auth_user"] = user["username"]
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

    st.caption(
        "Demo limitation: accounts exist only in the current Streamlit session "
        "and are lost when the session restarts. This is not production authentication."
    )


init_auth_state()
if not st.session_state.get("auth_user"):
    render_auth_page()
    st.stop()

with st.sidebar:
    st.write(f"Signed in as **{st.session_state['auth_user']}**")
    if st.button("Sign out", width='stretch'):
        st.session_state["auth_user"] = None
        st.rerun()


# --------------------------------- Data/model helpers ---------------------------------

def load_bundle(dataset_name):
    path = MODEL_DIR / DATASETS[dataset_name]["model"]
    if not path.exists():
        return None, f"Model file not found: {path}"
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        return None, "This model is temporarily unavailable. Please redeploy the app after dependencies finish updating."
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        return None, "The model bundle does not contain a 'pipeline' key."
    return bundle, None


def load_source(dataset_name):
    path = DATA_DIR / DATASETS[dataset_name]["csv"]
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def get_features(bundle):
    features = bundle.get("features")
    if features is not None and len(features):
        return list(features)
    try:
        return list(bundle["pipeline"].feature_names_in_)
    except Exception:
        return []


def decode_prediction(prediction, bundle):
    classes = bundle.get("classes")
    if classes is not None:
        try:
            return classes[int(prediction)]
        except (ValueError, TypeError, IndexError, KeyError):
            pass
    return prediction


def convert_frame(frame, features, source):
    missing = [feature for feature in features if feature not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(map(str, missing)))

    result = frame[features].copy()

    # Convert yes/no values only for columns that were numeric in the source data.
    for feature in features:
        if feature not in source.columns:
            continue
        sample = source[feature].dropna()
        if sample.empty:
            continue
        numeric = pd.to_numeric(sample, errors="coerce")
        if numeric.notna().mean() >= 0.8:
            mapping = {
                "yes": 1, "no": 0, "true": 1, "false": 0,
                "present": 1, "not present": 0,
            }
            result[feature] = result[feature].map(
                lambda value: mapping.get(value.strip().lower(), value)
                if isinstance(value, str) else value
            )
            result[feature] = pd.to_numeric(result[feature], errors="coerce")
    return result


def build_input_widgets(features, source, key_prefix):
    values = {}
    columns = st.columns(2)

    for index, feature in enumerate(features):
        with columns[index % 2]:
            series = source[feature] if feature in source.columns else pd.Series(dtype="object")
            non_null = series.dropna()
            numeric = pd.to_numeric(non_null, errors="coerce")
            is_numeric = not non_null.empty and numeric.notna().mean() >= 0.8

            if is_numeric:
                vals = numeric.dropna()
                default = float(vals.median()) if not vals.empty else 0.0
                min_value = float(vals.min()) if not vals.empty else 0.0
                max_value = float(vals.max()) if not vals.empty else max(default + 1.0, 1.0)
                step = 1.0 if vals.empty or all(float(v).is_integer() for v in vals.head(100)) else 0.1
                if min_value == max_value:
                    min_value -= step
                    max_value += step
                values[feature] = st.number_input(
                    str(feature),
                    min_value=min_value,
                    max_value=max_value,
                    value=min(max(default, min_value), max_value),
                    step=step,
                    key=f"{key_prefix}_{feature}",
                )
            else:
                categories = list(pd.unique(non_null.astype(str)))[:100]
                if categories:
                    values[feature] = st.selectbox(
                        str(feature), categories, key=f"{key_prefix}_{feature}"
                    )
                else:
                    values[feature] = st.text_input(
                        str(feature), key=f"{key_prefix}_{feature}"
                    )
    return values


def show_training_range_warnings(input_df, features, source):
    out_of_range = []
    for feature in features:
        if feature not in source.columns:
            continue
        training_values = pd.to_numeric(source[feature], errors="coerce").dropna()
        entered_value = pd.to_numeric(
            pd.Series([input_df.iloc[0][feature]]), errors="coerce"
        ).iloc[0]
        if training_values.empty or pd.isna(entered_value):
            continue
        train_min = float(training_values.min())
        train_max = float(training_values.max())
        if entered_value < train_min or entered_value > train_max:
            out_of_range.append({
                "Feature": str(feature),
                "Entered value": float(entered_value),
                "Training minimum": train_min,
                "Training maximum": train_max,
            })

    if out_of_range:
        st.warning(
            "Some entered values are outside the range observed in the training dataset. "
            "The model may be less reliable for these inputs."
        )
        st.dataframe(pd.DataFrame(out_of_range),width='stretch')


# --------------------------------- SHAP explanation ---------------------------------

def explain_with_shap(bundle, model_input, source, features):
    """
    Explain the current prediction with model-agnostic SHAP.
    Positive/negative impact refers to the model output, not medical causation.
    """
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "SHAP is not installed. Add 'shap' to requirements.txt and redeploy."
        ) from exc

    pipeline = bundle["pipeline"]
    background = source.reindex(columns=features).dropna()

    if background.empty:
        raise ValueError(
            "The cleaned training CSV has no complete background rows for SHAP."
        )

    background = background.sample(
        n=min(10, len(background)),
        random_state=42
    )
    background = convert_frame(background, features, source)

    categorical_decoders = {}

    def encode_for_shap(frame):
        encoded = frame.copy()
        for feature in features:
            if pd.api.types.is_numeric_dtype(background[feature].dtype):
                encoded[feature] = pd.to_numeric(
                    encoded[feature], errors="raise"
                ).astype(float)
                continue

            categories = pd.concat(
                [background[feature], model_input[feature]],
                ignore_index=True
            ).dropna().unique()
            decoder = {index: value for index, value in enumerate(categories)}
            encoder = {value: index for index, value in decoder.items()}
            encoded[feature] = encoded[feature].map(encoder).astype(float)
            if encoded[feature].isna().any():
                raise ValueError(
                    f"Could not encode categorical values for feature '{feature}'."
                )
            categorical_decoders[feature] = decoder
        return encoded

    def frame_for_prediction(data):
        frame = pd.DataFrame(data, columns=features)
        for feature, decoder in categorical_decoders.items():
            codes = pd.to_numeric(frame[feature], errors="raise").round().astype(int)
            frame[feature] = codes.map(decoder)
            if frame[feature].isna().any():
                raise ValueError(
                    f"Could not restore categorical values for feature '{feature}'."
                )
        return convert_frame(frame, features, source)

    background_for_shap = encode_for_shap(background)
    model_input_for_shap = encode_for_shap(model_input)

    # Explain the output corresponding to the class predicted for this record.
    if hasattr(pipeline, "predict_proba"):
        predicted_class = pipeline.predict(model_input)[0]
        classes = getattr(pipeline, "classes_", None)
        if classes is None:
            raise ValueError("The model does not expose its class labels.")

        matches = [
            i for i, class_value in enumerate(classes)
            if class_value == predicted_class
        ]
        if not matches:
            raise ValueError("Could not match the predicted class to model classes.")
        class_index = matches[0]

        def prediction_function(data):
            frame = frame_for_prediction(data)
            return pipeline.predict_proba(frame)[:, class_index]

        output_description = (
            f"model score for predicted class {decode_prediction(predicted_class, bundle)}"
        )

    elif hasattr(pipeline, "decision_function"):
        predicted_class = pipeline.predict(model_input)[0]
        classes = getattr(pipeline, "classes_", None)
        if classes is None:
            raise ValueError("The model does not expose its class labels.")
        matches = [
            i for i, class_value in enumerate(classes)
            if class_value == predicted_class
        ]
        if not matches:
            raise ValueError("Could not match the predicted class to model classes.")
        class_index = matches[0]

        def prediction_function(data):
            frame = frame_for_prediction(data)
            scores = np.asarray(pipeline.decision_function(frame))
            if scores.ndim == 1:
                return scores if class_index == 1 else -scores
            return scores[:, class_index]

        output_description = "decision score for the predicted class"

    else:
        # Regression path, used for the Parkinson's UPDRS estimate.
        def prediction_function(data):
            frame = frame_for_prediction(data)
            return pipeline.predict(frame)

        output_description = "predicted regression output"

    # Permutation SHAP works with many sklearn pipelines, including preprocessing.
    explainer = shap.Explainer(
        prediction_function,
        background_for_shap,
        algorithm="permutation"
    )

    # PermutationExplainer needs at least 2 * number_of_features + 1 evaluations.
    max_evals = max(2 * len(features) + 1, 100)
    explanation = explainer(model_input_for_shap, max_evals=max_evals)

    values = np.asarray(explanation.values)
    values = values.reshape(-1)

    if len(values) != len(features):
        raise ValueError(
            "SHAP returned a different number of feature contributions than expected."
        )

    result = pd.DataFrame({
        "Feature": [str(feature) for feature in features],
        "SHAP impact": values.astype(float),
    })
    result["Absolute impact"] = result["SHAP impact"].abs()
    result = result.sort_values("Absolute impact", ascending=False).head(10)

    return result, output_description


# --------------------------------- Image helpers ---------------------------------

def load_image_model():
    if not IMAGE_MODEL_PATH.exists():
        return None, None, (
            f"No trained image model found at `{IMAGE_MODEL_PATH}`. "
            "Image preview is available, but image prediction needs a compatible "
            "trained model."
        )
    if not IMAGE_CLASSES_PATH.exists():
        return None, None, (
            f"Missing class-name file: `{IMAGE_CLASSES_PATH}`. "
            "It must contain a JSON list in the same order as the model classes."
        )

    try:
        import tensorflow as tf
    except ImportError:
        return None, None, (
            "TensorFlow is not installed. Image prediction is unavailable until "
            "a compatible TensorFlow dependency and model are provided."
        )

    try:
        model = tf.keras.models.load_model(IMAGE_MODEL_PATH)
        class_names = json.loads(IMAGE_CLASSES_PATH.read_text(encoding="utf-8"))
        if not isinstance(class_names, list) or not class_names:
            raise ValueError("class_names.json must contain a non-empty JSON list.")
        return model, class_names, None
    except Exception as exc:
        return None, None, f"Could not load the image model: {exc}"


def predict_image(image, model, class_names):
    image = image.convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype="float32") / 255.0
    array = np.expand_dims(array, axis=0)
    output = model.predict(array, verbose=0)
    scores = np.asarray(output).reshape(-1)

    if len(scores) != len(class_names):
        raise ValueError(
            f"Model returned {len(scores)} scores, but class_names.json contains "
            f"{len(class_names)} labels."
        )

    best_index = int(np.argmax(scores))
    return class_names[best_index], scores


# --------------------------------- Main dashboard ---------------------------------

tabs = st.tabs([
    "Dashboard",
    "CSV batch prediction",
    "Medical image prediction",
])

with tabs[0]:
    st.subheader("Predict a condition")
    st.write(
        "Select a model, enter the required values, and run a prediction. "
        "This educational tool cannot diagnose disease."
    )

    selected_disease = st.selectbox(
        "Select model category",
        list(DATASETS.keys()),
        key="single_prediction_model",
    )

    selected_config = DATASETS[selected_disease]
    model_path = MODEL_DIR / selected_config["model"]

    if not model_path.exists():
        st.error(
            f"Model file is missing: {model_path}. "
            "Check that the model was uploaded to the repository's models folder."
        )
    else:
        bundle, model_error = load_bundle(selected_disease)
        source = load_source(selected_disease)

        if model_error:
            st.warning("This model is temporarily unavailable.")
        else:
            features = get_features(bundle)
            if not features:
                st.error("This model bundle does not list its required input features.")
            elif source.empty:
                st.error(
                    f"Training reference CSV is missing or empty: "
                    f"{DATA_DIR / selected_config['csv']}"
                )
            else:
                missing_source_features = [
                    feature for feature in features if feature not in source.columns
                ]
                if missing_source_features:
                    st.error(
                        "The cleaned CSV is missing model feature columns: "
                        + ", ".join(map(str, missing_source_features))
                    )
                else:
                    st.markdown("### Enter input values")
                    st.caption(
                        "Fields and example values come from the cleaned training dataset. "
                        "Use the same units and categories as the training data."
                    )

                    with st.form("single_patient_prediction"):
                        input_values = build_input_widgets(
                            features,
                            source,
                            f"single_{selected_disease}"
                        )
                        submitted = st.form_submit_button(
                            "Predict",
                            type="primary"
                        )

                    if submitted:
                        try:
                            input_df = pd.DataFrame([input_values])
                            show_training_range_warnings(input_df, features, source)
                            model_input = convert_frame(input_df, features, source)

                            prediction = bundle["pipeline"].predict(model_input)[0]
                            decoded = decode_prediction(prediction, bundle)

                            st.markdown("---")
                            st.subheader("Prediction result")

                            if selected_config.get("regression"):
                                st.metric(
                                    "Estimated total_UPDRS",
                                    f"{float(prediction):.3f}"
                                )
                                st.info(
                                    "This is a regression estimate, not a disease probability "
                                    "or a diagnosis."
                                )
                            else:
                                st.write(f"**Predicted class:** {decoded}")

                                probability = None
                                try:
                                    if hasattr(bundle["pipeline"], "predict_proba"):
                                        probabilities = bundle["pipeline"].predict_proba(
                                            model_input
                                        )[0]
                                        classes = getattr(
                                            bundle["pipeline"], "classes_", None
                                        )
                                        if classes is not None:
                                            for class_index, class_value in enumerate(classes):
                                                if class_value == prediction:
                                                    probability = (
                                                        float(probabilities[class_index]) * 100
                                                    )
                                                    break
                                except Exception:
                                    probability = None

                                if probability is not None:
                                    st.metric(
                                        "Predicted-class model score",
                                        f"{probability:.2f}%"
                                    )
                                    st.caption(
                                        "This is a model score, not necessarily a calibrated "
                                        "clinical probability."
                                    )
                                else:
                                    st.caption(
                                        "This model does not provide a class probability score."
                                    )

                            # Individual prediction explanation using SHAP.
                            st.markdown("---")
                            st.subheader("Features influencing this prediction")
                            st.caption(
                                "SHAP explains how the model's input features influence its "
                                "output for this record. It does not prove that a feature "
                                "caused a disease."
                            )

                            try:
                                shap_df, output_description = explain_with_shap(
                                    bundle,
                                    model_input,
                                    source,
                                    features
                                )

                                # Respect the earlier display preference to omit age/gender.
                                shap_display = shap_df[
                                    ~shap_df["Feature"].str.strip().str.lower().isin(
                                        {"age", "gender"}
                                    )
                                ].copy()

                                st.caption(
                                    f"Explanation of the {output_description}. "
                                    "Positive values push the explained output higher; "
                                    "negative values push it lower."
                                )

                                if shap_display.empty:
                                    st.info("No features are available to display.")
                                else:
                                    st.dataframe(
                                        shap_display[
                                            ["Feature", "SHAP impact"]
                                        ],
                                        hide_index=True,
                                        width='stretch'
                                    )
                                    st.markdown("#### SHAP impact chart")
                                    st.bar_chart(
                                        shap_display.set_index("Feature")["SHAP impact"]
                                    )
                                    st.caption(
                                        "Features are ordered by absolute SHAP impact. "
                                        "The sign indicates direction relative to the model output."
                                    )

                            except Exception as exc:
                                st.warning(
                                    "The prediction completed, but its SHAP explanation "
                                    "could not be generated."
                                )
                                st.code(str(exc))

                            st.caption(
                                "Model explanations describe statistical patterns learned "
                                "from the training data. They are not medical causes, "
                                "risk factors established for an individual, or treatment advice."
                            )

                        except Exception as exc:
                            st.error("Could not run the prediction with these values.")
                            st.code(str(exc))


with tabs[1]:
    st.subheader("CSV batch prediction")
    dataset_name = st.selectbox(
        "Choose a model category",
        list(DATASETS.keys()),
        key="csv_dataset"
    )
    config = DATASETS[dataset_name]
    bundle, error = load_bundle(dataset_name)

    if error:
        st.warning("This model is temporarily unavailable.")
    else:
        features = get_features(bundle)
        source = load_source(dataset_name)

        if not features:
            st.error("The model bundle does not list its input features.")
        elif source.empty:
            st.error(
                f"Training reference CSV is missing or empty: "
                f"{DATA_DIR / config['csv']}"
            )
        else:
            st.write(
                "Upload a CSV with one record per row and all required feature columns."
            )
            st.caption("Column names must match the model's training features exactly.")
            uploaded_csv = st.file_uploader(
                "Choose CSV file",
                type=["csv"],
                key="batch_csv"
            )

            if uploaded_csv is not None:
                try:
                    input_df = pd.read_csv(uploaded_csv)
                    st.write(f"Uploaded rows: {len(input_df)}")
                    st.dataframe(input_df.head(), width='stretch')

                    missing = [feature for feature in features if feature not in input_df.columns]
                    if missing:
                        st.error(
                            "Missing required columns: "
                            + ", ".join(map(str, missing))
                        )
                    elif st.button("Run batch predictions", type="primary"):
                        model_input = convert_frame(input_df, features, source)
                        predictions = bundle["pipeline"].predict(model_input)

                        output_df = input_df.copy()
                        probabilities = None
                        if config.get("regression"):
                            output_df["Estimated total_UPDRS"] = predictions
                        else:
                            output_df["Predicted class"] = [
                                str(decode_prediction(value, bundle))
                                for value in predictions
                            ]

                            if hasattr(bundle["pipeline"], "predict_proba"):
                                probabilities = bundle["pipeline"].predict_proba(
                                    model_input
                                )
                                output_df["Highest model score"] = probabilities.max(axis=1)

                        output_df["Selected model category"] = dataset_name

                        st.success("Batch prediction completed.")
                        st.dataframe(output_df, width='stretch')
                        class_scores = None
                        if probabilities is not None:
                            classes = getattr(
                                bundle["pipeline"],
                                "classes_",
                                range(probabilities.shape[1])
                            )
                            class_scores = [
                                {
                                    str(decode_prediction(class_value, bundle)): float(score)
                                    for class_value, score in zip(classes, row_scores)
                                }
                                for row_scores in probabilities
                            ]

                        input_records = json.loads(
                            input_df[features].to_json(orient="records")
                        )
                        success, message = save_prediction_batch(
                            st.write("Save status:", success),
                            st.write("Database response:", message),
                            user_email=st.session_state.get("auth_user", "guest"),
                            category=dataset_name,
                            inputs=input_records,
                            results=predictions,
                            scores=class_scores,
                        )
                        if success:
                            st.success(message)
                        else:
                            st.warning(
                                "Batch predictions completed, but history could not be saved."
                            )
                            st.caption(message)
                        st.download_button(
                            "Download prediction report (CSV)",
                            output_df.to_csv(index=False).encode("utf-8"),
                            file_name="batch_prediction_report.csv",
                            mime="text/csv",
                        )
                        st.caption(
                            "Batch outputs are model estimates, not medical diagnoses. "
                            "Scores are not necessarily calibrated probabilities."
                        )

                except Exception as exc:
                    st.error("Could not process this CSV.")
                    st.code(str(exc))


with tabs[2]:
    st.subheader("Medical image prediction")
    st.write(
        "Upload an image for preview. Actual predictions are available only when "
        "a separately trained compatible image model is provided."
    )
    st.info(
        "Different medical image tasks require appropriately trained and validated models. "
        "A generic image model cannot reliably diagnose arbitrary medical images."
    )

    image_type = st.selectbox(
        "Image type",
        ["Chest X-ray", "Brain MRI", "Skin image", "Other medical image"],
    )
    uploaded_image = st.file_uploader(
        "Upload medical image",
        type=["png", "jpg", "jpeg"],
        key="medical_image",
    )

    if uploaded_image is not None:
        try:
            image = Image.open(uploaded_image)
            st.image(
                image,
                caption=f"Uploaded image: {image_type}",
                width='stretch'
            )

            model, class_names, model_error = load_image_model()
            if model_error:
                st.warning(model_error)
            else:
                st.caption(
                    "The image preprocessing must match the image model's training setup. "
                    "This code uses 224×224 RGB images scaled to [0, 1]."
                )

                if st.button("Predict image class", type="primary"):
                    try:
                        predicted_class, scores = predict_image(
                            image,
                            model,
                            class_names
                        )

                        st.subheader("Image model output")
                        st.write(f"Predicted class: **{predicted_class}**")

                        if len(scores):
                            st.metric(
                                "Top image-class model score",
                                f"{float(max(scores)) * 100:.2f}%"
                            )

                        st.warning(
                            "This is an image-model score, not a confirmed disease probability "
                            "or diagnosis. Consult a qualified healthcare professional."
                        )

                        report = pd.DataFrame([{
                            "Image filename": uploaded_image.name,
                            "Selected image type": image_type,
                            "Predicted class": predicted_class,
                            "Generated at": datetime.now().isoformat(timespec="seconds"),
                            "Model scores": json.dumps({
                                name: float(score)
                                for name, score in zip(class_names, scores)
                            }),
                        }])

                        st.download_button(
                            "Download image prediction report",
                            report.to_csv(index=False).encode("utf-8"),
                            file_name="image_prediction_report.csv",
                            mime="text/csv",
                        )

                    except Exception as exc:
                        st.error("Image prediction failed.")
                        st.code(str(exc))

        except Exception as exc:
            st.error(f"Could not open this image: {exc}")
