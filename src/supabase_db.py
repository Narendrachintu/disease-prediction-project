import streamlit as st
from supabase import create_client, Client

@st.cache_resource
def get_supabase_client() -> Client:
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


def save_prediction(user_email, category, result, inputs, scores=None):
    try:
        supabase = get_supabase_client()

        data = {
            "user_email": user_email,
            "category": category,
            "predicted_result": str(result),
            "input_data": inputs,
            "model_scores": scores,
        }

        supabase.table("prediction_history").insert(data).execute()
        return True, "Prediction saved successfully."

    except Exception as error:
        return False, f"Database error: {error}"


def save_prediction_batch(user_email, category, inputs, results, scores=None):
    if len(inputs) != len(results):
        return False, "Prediction inputs and results have different lengths."
    if scores is not None and len(scores) != len(results):
        return False, "Prediction scores and results have different lengths."
    if len(results) == 0:
        return True, "There are no predictions to save."

    records = [
        {
            "user_email": user_email,
            "category": category,
            "predicted_result": str(result),
            "input_data": input_data,
            "model_scores": scores[index] if scores is not None else None,
        }
        for index, (input_data, result) in enumerate(zip(inputs, results))
    ]

    try:
        supabase = get_supabase_client()
        supabase.table("prediction_history").insert(records).execute()
        return True, f"Saved {len(records)} predictions."
    except Exception as error:
        return False, f"Database error: {error}"


def get_prediction_history(user_email):
    try:
        supabase = get_supabase_client()

        response = (
            supabase.table("prediction_history")
            .select("*")
            .eq("user_email", user_email)
            .order("created_at", desc=True)
            .execute()
        )

        return response.data, None

    except Exception as error:
        return None, str(error)