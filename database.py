
import streamlit as st
from supabase import create_client

@st.cache_resource
def get_supabase_client():

    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]

    client = create_client(url, key)

    return client


def save_prediction(record):

    supabase = get_supabase_client()

    response = (
        supabase
        .table("predictions")
        .insert(record)
        .execute()
    )

    return response


def get_prediction_history(limit=100):

    supabase = get_supabase_client()

    response = (
        supabase
        .table("predictions")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )

    return response.data
