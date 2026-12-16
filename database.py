import streamlit as st
from supabase import create_client


@st.cache_resource
def get_supabase_client():
    """Create and cache the Supabase connection."""
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


def save_prediction(record: dict):
    """Save one prediction record to Supabase."""
    supabase = get_supabase_client()
    return supabase.table("predictions").insert(record).execute()


def get_prediction_history(limit: int = 100):
    """Return the most recent prediction records."""
    supabase = get_supabase_client()
    response = (
        supabase.table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return response.data
