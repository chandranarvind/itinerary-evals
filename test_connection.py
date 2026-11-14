from dotenv import load_dotenv
load_dotenv()

from langfuse import get_client
print("Connected:", get_client().auth_check())
