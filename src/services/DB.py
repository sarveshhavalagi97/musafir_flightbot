from pymongo import MongoClient
from datetime import datetime
from typing import Dict, Optional
from fastapi.responses import JSONResponse
import logging

logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, mongo_uri: str):
        self.client = MongoClient(mongo_uri)
        self.db = self.client.flightbot
        self.chat_history = self.db.chat_history

    def save_session_data(
        self,
        org_id: str,
        user_id: str,
        profile_id: str,
        session_id: str,
        user_input: str,
        bot_response: str,
        extracted_params: Optional[Dict] = None
    ) -> None:
        """Save chat and flight data with nested org -> user -> profile -> sessions"""

        # Format for single message
        message_data = {
            "timestamp": datetime.utcnow(),
            "user_message": user_input,
            "bot_response": bot_response
        }

        # Prepare flight params (only store what comes, no hard defaults)
        flight_params = extracted_params if extracted_params else {}

        # Check if user exists
        existing_user = self.chat_history.find_one({"user_id": user_id})

        if not existing_user:
            # New user -> insert org, user, profile, and session
            self.chat_history.insert_one({
                "org_id": org_id,
                "user_id": user_id,
                "profiles": [
                    {
                        "profile_id": profile_id,
                        "sessions": [
                            {
                                "session_id": session_id,
                                "content": [message_data],
                                "flight_params": flight_params
                            }
                        ]
                    }
                ]
            })
            return

        # Check if profile exists for this user
        profile_exists = self.chat_history.find_one(
            {"user_id": user_id, "profiles.profile_id": profile_id}
        )

        if not profile_exists:
            # Add new profile with session
            self.chat_history.update_one(
                {"user_id": user_id},
                {
                    "$push": {
                        "profiles": {
                            "profile_id": profile_id,
                            "sessions": [
                                {
                                    "session_id": session_id,
                                    "content": [message_data],
                                    "flight_params": flight_params
                                }
                            ]
                        }
                    }
                }
            )
            return

        # Check if session exists inside this profile
        session_exists = self.chat_history.find_one(
            {"user_id": user_id, "profiles.profile_id": profile_id, "profiles.sessions.session_id": session_id}
        )

        if not session_exists:
            # Add new session under profile
            self.chat_history.update_one(
                {"user_id": user_id, "profiles.profile_id": profile_id},
                {
                    "$push": {
                        "profiles.$.sessions": {
                            "session_id": session_id,
                            "content": [message_data],
                            "flight_params": flight_params
                        }
                    }
                }
            )
        else:
            # Update existing session: add new message, update params if provided
            update_ops = {
                "$push": {"profiles.$[p].sessions.$[s].content": message_data}
            }
            if extracted_params and any(extracted_params.values()):
                update_ops["$set"] = {"profiles.$[p].sessions.$[s].flight_params": flight_params}

            self.chat_history.update_one(
                {"user_id": user_id},
                update_ops,
                array_filters=[
                    {"p.profile_id": profile_id},
                    {"s.session_id": session_id}
                ]
            )

    def validate_collection(self, db_name: str, db_collection: str) -> JSONResponse:
        db = self.client[db_name]
        if db_collection not in db.list_collection_names():
            return JSONResponse(
                content={
                    "status": "error",
                    "message": f"collection {db_collection} not found"
                },
                status_code=404
            )
        db.drop_collection(db_collection)
        if db_collection not in db.list_collection_names():
            return JSONResponse(
                content={
                    "status": "successful",
                    "message": f"collection {db_collection} deleted successfully from {db_name}"
                },
                status_code=200
            )
        return JSONResponse(
            content={
                "status": "error",
                "message": "error in deleting the collection"
            },
            status_code=500
        )
