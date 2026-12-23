import streamlit as st
from supabase import create_client

try:
    supabase = create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )

    response = (
        supabase.table("prediction_history")
        .select("id")
        .limit(1)
        .execute()
    )

    print("SUCCESS: Supabase is connected!")
    print("Database response:", response.data)

except Exception as error:
    print("CONNECTION FAILED:")
    print(error)