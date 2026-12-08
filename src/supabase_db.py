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