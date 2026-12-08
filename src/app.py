from pathlib import Path
import json
import hashlib
import hmac
import secrets
from datetime import datetime

import joblib
import pandas as pd
import streamlit as st
from PIL import Image

# Optional image-model libraries are imported only when image prediction is used.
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
    # Display label retained as requested. This still uses the metabolic model.
    "Breast Cancer": {
        "model": "Metabolic_BestModel.joblib",
        "csv": "dataR2_clean.csv",
        "target": "Classification",
        "display_only": True,
    },
    "Heart Failure Outcome": {
        "model": "HeartFailure_BestModel.joblib",
        "csv": "heart_clean.csv",
        "target": "DEATH_EVENT",
    },
    "Diabetes Readmission": {
        "model": "Diabetes_BestModel.joblib",
        "csv": "diabetes_readmission_clean.csv",
        "target": None,
    },
    "Parkinson's": {
        "model": "Parkinsons_BestModel.joblib",
        "csv": "parkinsons_clean.csv",
        "target": None,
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
    '<p>Tabular CSV predictions and medical-image model testing</p></div>',
    unsafe_allow_html=True,
)

st.warning(
    "Educational project only—not a medical diagnostic tool. Do not use these "
    "outputs to make treatment decisions. A qualified healthcare professional "
    "must interpret real medical findings."
)

def password_hash(password, salt):
    """Hash a password with PBKDF2; this is a local educational login, not production auth."""
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt.encode("utf-8"), 200_000
    ).hex()


def init_auth_state():
    defaults = {
        "auth_users": {},
        "auth_user": None,
        "auth_mode": "Sign in",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_auth_page():
    """Show sign-in/sign-up before the app dashboard."""
    init_auth_state()

    st.markdown(
        """
        <style>
        .auth-wrap { max-width: 520px; margin: 2rem auto; padding: 1.6rem;
                     background: rgba(255,255,255,.78); border: 1px solid #dce7ef;
                     border-radius: 18px; box-shadow: 0 10px 28px rgba(20,50,70,.08); }
        .auth-brand { font-size: 2rem; font-weight: 750; color: #12334c; margin-bottom: .25rem; }
        .auth-sub { color: #536779; margin-bottom: 1.2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="auth-wrap">', unsafe_allow_html=True)
    st.markdown('<div class="auth-brand">🩺 CarePredict</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="auth-sub">Sign in or create an account to open the prediction dashboard.</div>',
        unsafe_allow_html=True,
    )

    mode = st.radio(
        "Account",
        ["Sign in", "Create account"],
        horizontal=True,
        key="auth_mode_radio",
        label_visibility="collapsed",
    )

    if mode == "Create account":
        with st.form("create_account_form"):
            username = st.text_input("Username", max_chars=40).strip()
            email = st.text_input("Email (optional)", max_chars=120).strip().lower()
            password = st.text_input("Password", type="password", max_chars=128)
            confirm = st.text_input("Confirm password", type="password", max_chars=128)
            create = st.form_submit_button("Create account", type="primary", use_container_width=True)

        if create:
            normalized = username.lower()
            if len(username) < 3:
                st.error("Username must contain at least 3 characters.")
            elif not password or len(password) < 8:
                st.error("Use a password with at least 8 characters.")
            elif password != confirm:
                st.error("Passwords do not match.")
            elif normalized in st.session_state["auth_users"]:
                st.error("That username already exists in this session.")
            else:
                salt = secrets.token_hex(16)
                st.session_state["auth_users"][normalized] = {
                    "username": username,
                    "email": email,
                    "salt": salt,
                    "password_hash": password_hash(password, salt),
                }
                st.success("Account created for this session. Select Sign in to continue.")
    else:
        with st.form("sign_in_form"):
            username = st.text_input("Username", max_chars=40).strip()
            password = st.text_input("Password", type="password", max_chars=128)
            login = st.form_submit_button("Sign in", type="primary", use_container_width=True)

        if login:
            normalized = username.lower()
            user = st.session_state["auth_users"].get(normalized)
            if not user:
                st.error("Account not found in this session. Create an account first.")
            else:
                submitted_hash = password_hash(password, user["salt"])
                if hmac.compare_digest(submitted_hash, user["password_hash"]):
                    st.session_state["auth_user"] = user["username"]
                    st.rerun()
                else:
                    st.error("Incorrect username or password.")

    st.markdown("</div>", unsafe_allow_html=True)
    st.caption(
        "Demo limitation: accounts exist only in the current Streamlit session and are lost "
        "when the session restarts. This is not production-grade authentication."
    )


def load_bundle(dataset_name):
    path = MODEL_DIR / DATASETS[dataset_name]["model"]
    if not path.exists():
        return None, f"Model file not found: {path}"
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        return None, f"Could not load model file: {exc}"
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
    if features:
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

    # Convert yes/no to 1/0 only when the corresponding training CSV column
    # appears predominantly numeric. Otherwise leave strings for the pipeline's
    # own categorical preprocessing.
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


def load_image_model():
    if not IMAGE_MODEL_PATH.exists():
        return None, None, (
            f"No trained image model found at `{IMAGE_MODEL_PATH}`. "
            "Image upload and preview will work, but image prediction is not "
            "available until a compatible model is trained and placed there."
        )
    if not IMAGE_CLASSES_PATH.exists():
        return None, None, (
            f"Missing class-name file: `{IMAGE_CLASSES_PATH}`. Create a JSON "
            "list of class labels in the same order used during training."
        )
    try:
        import tensorflow as tf
    except ImportError:
        return None, None, (
            "TensorFlow is not installed. Install the dependency with "
            "`pip install tensorflow` in your project environment."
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
    import numpy as np

    # This preprocessing is a common default, NOT universal. The image model
    # must have been trained using 224x224 RGB images scaled to [0, 1].
    image = image.convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype="float32") / 255.0
    array = np.expand_dims(array, axis=0)
    output = model.predict(array, verbose=0)
    scores = np.asarray(output).reshape(-1)

    if len(scores) != len(class_names):
        raise ValueError(
            f"Model returned {len(scores)} scores, but class_names.json contains "
            f"{len(class_names)} labels. Match the class list to the trained model."
        )

    best_index = int(np.argmax(scores))
    return class_names[best_index], scores


# Simple sign-in/sign-up gate for the educational app.
init_auth_state()
if not st.session_state.get("auth_user"):
    render_auth_page()
    st.stop()

with st.sidebar:
    st.write(f"Signed in as **{st.session_state['auth_user']}**")
    if st.button("Sign out", use_container_width=True):
        st.session_state["auth_user"] = None
        st.rerun()

tabs = st.tabs([
    "Dashboard",
    "CSV batch prediction",
    "Medical image prediction",
])

with tabs[0]:
    st.subheader("Predict a condition")
    st.write(
        "Select an available model, enter the required values, and run a prediction. "
        "This educational tool cannot diagnose disease."
    )

    # Show all six requested categories in the selector.
    # A category without a compatible trained model can be selected for visibility,
    # but prediction is disabled with an explanation rather than using another disease's model.
    all_disease_categories = [
        "Kidney Disease",
        "Liver Disease",
        "Breast Cancer",
        "Heart Failure Outcome",
        "Diabetes Readmission",
        "Parkinson's",
    ]

    selected_disease = st.selectbox(
        "Select disease/model",
        all_disease_categories,
        key="single_prediction_model",
    )

    selected_config = DATASETS.get(selected_disease)
    model_path = MODEL_DIR / selected_config["model"] if selected_config else None

    if not selected_config:
        st.warning(
            "This category is listed in the selector, but its dataset/model configuration "
            "is not defined in the current app."
        )
    elif not model_path.exists():
        st.warning(
            f"No trained model file is available for **{selected_disease}**. "
            "Prediction is unavailable until a compatible model is provided. "
            "The app will not substitute another disease's model."
        )
    else:
        bundle, model_error = load_bundle(selected_disease)
        source = load_source(selected_disease)

        if model_error:
            st.error(model_error)
        else:
            features = get_features(bundle)
            if not features:
                st.error("This model bundle does not list its required input features.")
            else:
                st.markdown("### Enter patient details")
                st.caption(
                    "Fields and example values are based on the selected model's training data. "
                    "Use the same units and categories as the training dataset."
                )
                with st.form("single_patient_prediction"):
                    input_values = {}
                    cols = st.columns(2)
                    for idx, feature in enumerate(features):
                        with cols[idx % 2]:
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
                                input_values[feature] = st.number_input(
                                    str(feature),
                                    min_value=min_value,
                                    max_value=max_value,
                                    value=min(max(default, min_value), max_value),
                                    step=step,
                                    key=f"single_{selected_disease}_{feature}",
                                )
                            else:
                                categories = list(pd.unique(non_null.astype(str)))[:100]
                                if categories:
                                    input_values[feature] = st.selectbox(
                                        str(feature),
                                        categories,
                                        key=f"single_{selected_disease}_{feature}",
                                    )
                                else:
                                    input_values[feature] = st.text_input(
                                        str(feature),
                                        key=f"single_{selected_disease}_{feature}",
                                    )

                    submitted = st.form_submit_button("Predict", type="primary")

                if submitted:
                    try:
                        input_df = pd.DataFrame([input_values])

                        # Compare numeric inputs with the observed training-data range.
                        out_of_range = []
                        for feature in features:
                            if feature not in source.columns:
                                continue
                            training_values = pd.to_numeric(source[feature], errors="coerce").dropna()
                            entered_value = pd.to_numeric(
                                pd.Series([input_values.get(feature)]), errors="coerce"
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
                                "The model may be less reliable for these values."
                            )
                            st.dataframe(pd.DataFrame(out_of_range), use_container_width=True)
                        model_input = convert_frame(input_df, features, source)
                        prediction = bundle["pipeline"].predict(model_input)[0]
                        decoded = decode_prediction(prediction, bundle)
                        st.markdown("---")
                        st.subheader("Prediction result")

                        pred_text = str(decoded)
                        normalized = pred_text.strip().lower()
                        negative_tokens = {"0", "0.0", "false", "no", "negative", "normal", "not affected", "not present"}
                        positive_tokens = {"1", "1.0", "true", "yes", "positive", "affected", "disease", "present"}
                        if normalized in positive_tokens:
                            st.error(
                                f"The model predicts a positive result for **{selected_disease}**. "
                                "Please consult a qualified doctor for evaluation and confirmation."
                            )
                        elif normalized in negative_tokens:
                            st.success(
                                f"The model predicts a negative result for **{selected_disease}**. "
                                "This does not rule out disease. Consult a doctor if you have symptoms or concerns."
                            )
                        else:
                            st.info(
                                f"Predicted class: **{pred_text}**. "
                                "Confirm the meaning of this class in the dataset documentation."
                            )

                        probability = None
                        try:
                            if hasattr(bundle["pipeline"], "predict_proba"):
                                probabilities = bundle["pipeline"].predict_proba(model_input)[0]
                                classes = getattr(bundle["pipeline"], "classes_", None)
                                if classes is not None:
                                    for class_idx, class_value in enumerate(classes):
                                        if class_value == prediction:
                                            probability = float(probabilities[class_idx]) * 100
                                            break
                                if probability is None and len(probabilities):
                                    probability = float(max(probabilities)) * 100
                        except Exception:
                            probability = None

                        if probability is not None:
                            st.metric("Model-estimated score", f"{probability:.2f}%")
                            st.caption(
                                "This is a model score, not a confirmed probability of having a disease "
                                "and may not be medically calibrated."
                            )
                        else:
                            st.info("This model does not provide predict_proba, so a percentage cannot be shown reliably.")

                        importance_df = pd.DataFrame(columns=["Feature", "Importance (%)"])
                        try:
                            pipeline = bundle["pipeline"]
                            candidates = [pipeline]
                            named_steps = getattr(pipeline, "named_steps", None)
                            if named_steps:
                                candidates.extend(reversed(list(named_steps.values())))
                            raw_importance = None
                            for estimator in candidates:
                                if hasattr(estimator, "feature_importances_"):
                                    candidate = estimator.feature_importances_
                                    if len(candidate) == len(features):
                                        raw_importance = [abs(float(v)) for v in candidate]
                                        break
                                if hasattr(estimator, "coef_"):
                                    import numpy as np
                                    candidate = np.asarray(estimator.coef_, dtype=float)
                                    if candidate.ndim == 1:
                                        candidate = np.abs(candidate)
                                    else:
                                        candidate = np.mean(np.abs(candidate), axis=0)
                                    if len(candidate) == len(features):
                                        raw_importance = [float(v) for v in candidate]
                                        break
                            if raw_importance is not None and sum(raw_importance) > 0:
                                total = sum(raw_importance)
                                importance_df = pd.DataFrame({
                                    "Feature": features,
                                    "Importance (%)": [v / total * 100 for v in raw_importance],
                                }).sort_values("Importance (%)", ascending=False).head(10)
                        except Exception:
                            pass

                        st.subheader("Features Influencing the Model Prediction")
                        st.caption(
                            "These features are ranked by the model when supported. The ranges below show "
                            "the values observed in the training dataset—not medically safe or normal ranges."
                        )

                        if not importance_df.empty:
                            feature_names = importance_df["Feature"].astype(str).tolist()
                            feature_range_rows = []
                            excluded_features = {"age", "gender"}

                            for feature_name in feature_names:
                                # Exclude Age and Gender from this display.
                                if str(feature_name).strip().lower() in excluded_features:
                                    continue

                                if feature_name not in source.columns:
                                    range_value = "Not available in dataset"
                                else:
                                    series = source[feature_name].dropna()
                                    numeric_series = pd.to_numeric(series, errors="coerce")
                                    if not series.empty and numeric_series.notna().mean() >= 0.8:
                                        range_value = (
                                            f"{numeric_series.min():g} to {numeric_series.max():g}"
                                        )
                                    else:
                                        examples = list(pd.unique(series.astype(str)))[:8]
                                        range_value = (
                                            ", ".join(examples) + (" …" if series.nunique() > 8 else "")
                                            if examples else "Not available in dataset"
                                        )

                                feature_range_rows.append({
                                    "Training-data range / values": range_value
                                })

                            # Display only the right-hand range/value column, as requested.
                            st.dataframe(
                                pd.DataFrame(feature_range_rows),
                                hide_index=True,
                                use_container_width=True,
                            )
                        else:
                            st.info(
                                "This model does not expose compatible feature-importance values or coefficients. "
                                "The app cannot reliably rank which features influenced the prediction."
                            )

                        st.caption(
                            "For health decisions, there is no single universal safe range for every feature. "
                            "Use clinical reference ranges supplied by a healthcare professional or laboratory."
                        )

                        if selected_config.get("display_only"):
                            st.warning(
                                "Important: this option uses the metabolic classification model. "
                                "It does not predict breast cancer and must not be interpreted as a breast cancer result."
                            )

                    except Exception as exc:
                        st.error("Could not run the prediction with these values.")
                        st.code(str(exc))

with tabs[1]:
    st.subheader("CSV batch prediction")
    dataset_name = st.selectbox("Choose a dataset/model", list(DATASETS.keys()), key="csv_dataset")
    config = DATASETS[dataset_name]
    bundle, error = load_bundle(dataset_name)

    if error:
        st.error(error)
    else:
        features = get_features(bundle)
        source = load_source(dataset_name)
        if not features:
            st.error("The model bundle does not list its input features.")
        else:
            st.write("Upload a CSV with one record per row and all required feature columns.")
            st.caption("Column names must match the model's training features exactly.")
            uploaded_csv = st.file_uploader("Choose CSV file", type=["csv"], key="batch_csv")

            if uploaded_csv is not None:
                try:
                    input_df = pd.read_csv(uploaded_csv)
                    st.write(f"Uploaded rows: {len(input_df)}")
                    st.dataframe(input_df.head(), use_container_width=True)
                    missing = [f for f in features if f not in input_df.columns]
                    if missing:
                        st.error("Missing required columns: " + ", ".join(map(str, missing)))
                    elif st.button("Run batch predictions", type="primary"):
                        model_input = convert_frame(input_df, features, source)

                        range_rows = []
                        for feature in features:
                            if feature not in source.columns or feature not in model_input.columns:
                                continue
                            training_values = pd.to_numeric(source[feature], errors="coerce").dropna()
                            entered_values = pd.to_numeric(model_input[feature], errors="coerce")
                            if training_values.empty:
                                continue
                            train_min = float(training_values.min())
                            train_max = float(training_values.max())
                            for row_index, value in entered_values.items():
                                if pd.notna(value) and (value < train_min or value > train_max):
                                    range_rows.append({
                                        "CSV row": int(row_index) + 1,
                                        "Feature": str(feature),
                                        "Entered value": float(value),
                                        "Training minimum": train_min,
                                        "Training maximum": train_max,
                                    })
                        if range_rows:
                            st.warning(
                                "Some CSV values are outside the ranges observed in the training dataset."
                            )
                            st.dataframe(pd.DataFrame(range_rows), use_container_width=True)

                        predictions = bundle["pipeline"].predict(model_input)
                        output_df = input_df.copy()
                        output_df["Predicted class"] = [
                            str(decode_prediction(p, bundle)) for p in predictions
                        ]
                        output_df["Selected model category"] = dataset_name

                        try:
                            if hasattr(bundle["pipeline"], "predict_proba"):
                                probs = bundle["pipeline"].predict_proba(model_input)
                                output_df["Highest model score"] = probs.max(axis=1)
                        except Exception:
                            pass

                        st.success("Batch prediction completed.")
                        st.dataframe(output_df, use_container_width=True)
                        st.download_button(
                            "Download prediction report (CSV)",
                            output_df.to_csv(index=False).encode("utf-8"),
                            file_name="batch_prediction_report.csv",
                            mime="text/csv",
                        )
                        if config.get("display_only"):
                            st.warning(
                                "These are metabolic-classification results. "
                                "They must not be interpreted as breast cancer predictions."
                            )
                        st.caption(
                            "Model scores are not necessarily calibrated medical probabilities. "
                            "Verify class meanings against the dataset documentation."
                        )
                except Exception as exc:
                    st.error("Could not process this CSV.")
                    st.code(str(exc))

with tabs[2]:
    st.subheader("Medical image prediction")
    st.write(
        "Upload an image for preview. Actual predictions become available only "
        "after you provide a separately trained image model compatible with this app."
    )
    st.info(
        "For multiple medical image types, you need one model trained on a clearly "
        "defined set of image categories, or separate models for each modality/task. "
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
            st.image(image, caption=f"Uploaded image: {image_type}", use_container_width=True)

            model, class_names, model_error = load_image_model()
            if model_error:
                st.warning(model_error)
            else:
                st.caption(
                    "The model's input preprocessing must match its training setup "
                    "(this app currently uses 224×224 RGB and pixel scaling to [0,1])."
                )
                if st.button("Predict image class", type="primary"):
                    try:
                        predicted_class, scores = predict_image(image, model, class_names)
                        st.subheader("Image model output")
                        st.write(f"Predicted class: **{predicted_class}**")
                        if len(scores):
                            st.metric("Top image-class model score", f"{float(max(scores)) * 100:.2f}%")
                        st.warning(
                            "This is an image-model score, not a confirmed probability of disease. "
                            "Consult a qualified doctor for medical interpretation."
                        )
                        st.caption(
                            "No graph is displayed. Feature names can only be reported when supported by the selected model."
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
                        st.warning(
                            "Research/educational output only. This is not a diagnosis. "
                            "Do not use it to delay medical care."
                        )
                    except Exception as exc:
                        st.error("Image prediction failed.")
                        st.code(str(exc))
        except Exception as exc:
            st.error(f"Could not open this image: {exc}")
