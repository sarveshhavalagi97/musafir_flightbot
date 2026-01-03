import asyncio
import cloudscraper
import requests
import logging
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ValidationError
from typing import Any, Dict
import json
import os
from dotenv import load_dotenv
import sys
sys.path.append("..")
from services.DB import DatabaseManager 

load_dotenv()

logger = logging.getLogger(__name__)

# MCP Configuration
MONGODB_URI = os.getenv("MONGODB_URI")
API_BASE = os.getenv("API_BASE")

# Configure logging to file and stdout
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     handlers=[
#         logging.FileHandler("/app/logs/flight_search.log", mode="a", encoding="utf-8"),
#         logging.StreamHandler()  # Also log to stdout for kubectl logs
#     ],
# )

# Initialize DatabaseManager from mongo.py
try:
    db_manager = DatabaseManager(MONGODB_URI)
    logger.info(f"database connected with URI:  {MONGODB_URI}")
except Exception as e:
    logger.error(f"database not initialized, error: {e}")
    raise

# Initialize MCP server with streamable-http transport
mcp = FastMCP("FlightSearch", host="0.0.0.0", port=9002)

# Pydantic model for request validation
class FlightSearchPayload(BaseModel):
    Context: Dict[str, Any]
    Request: Dict[str, Any]

class DatabaseOperationPayload(BaseModel):
    command: str
    org_id: str
    user_id: str
    profile_id: str  # e.g., "save_session", "save_embedding"
    session_id: str
    data: Dict[str, Any]

API_BASE = "https://saas.qa.api.musafirbiz.com/api/v1"
FIRST_URL = f"{API_BASE}/flight/list"
POLL_URL = f"{API_BASE}/meta/flight/list/result"

@mcp.tool()
async def flights(payload: dict):
    """
    Async function that polls for flight search results and collects all partial polls.
    Returns a single JSON with all poll data for easy client consumption.
    """
    try:
        logger.info("🔤 Sending initial search request...")
        search_request = FlightSearchPayload(**payload)
        scraper = cloudscraper.create_scraper()
        headers = {"X-Authorized-Identity": "ewogICAgIlRhYXNJZCI6ICI2N2EyZmNkM2FhMGI1ZjA2MTk2MzhjM2QiLAogICAgIlRtY0lkIjogIjY3NjI2Y2JkYjYzYzY2YzRhYjI3MTBjNSIsCiAgICAiVG1jRW50aXR5SWQiOiI2NzYyNmNiZGI2M2M2NmM0YWIyMzRjZiIsCiAgICAiT3JnYW5pemF0aW9uSWQiOiAiNjc2MjZlZjFiNjNjNjZjNGFiMjcxMGM2IiwKICAgICJPcmdFbnRpdHlJZCI6IjY3YjQ4YzU3Y2ZhOWE4ZGMzMmIzOGRmZiIsCiAgICAiT3JnYW5pemF0aW9uTmFtZSI6ICJQYWkgbW9iaWxlIiwKICAgICJVc2VySWQiOiAiNjc4OGM4NTUyOTAyNmQ0M2MyOWUzYTBmIiwKICAgICJQcm9maWxlSWQiOiAiNjdjNTZiYWNmNWYxZTc3ZjU5NzE4MDgzIiwKICAgICJFbWFpbElkIjogInN1bWFudGhAbWFpbC5jb20iLAogICAgIkZpcnN0TmFtZSI6ICJKb2huIiwKICAgICJMYXN0TmFtZSI6ICJEb2UiLAogICAgIkFjY2Vzc0xldmVsIjogIkFkbWluIiwKICAgICJTY29wZSI6ICJGdWxsIgp9"}

        # Initial API call to get SearchKey/SearchToken
        first_resp = scraper.post(FIRST_URL, json=search_request.model_dump(), headers=headers)
        first_resp.raise_for_status()
        first_data = first_resp.json()
        logger.info("✅ First API response received:\n%s", json.dumps(first_data, indent=2))

        ctx_data = first_data.get("Context", {})
        resp_data = first_data.get("Response", {})
        search_key = resp_data.get("SearchKey")
        search_token = resp_data.get("SearchToken")
        tracking_id = ctx_data.get("TrackingId")
        transaction_id = ctx_data.get("TransactionId")

        if not all([search_key, search_token]):
            error_resp = {
                "status": "error",
                "message": "Missing SearchKey/SearchToken in the first response"
            }
            logger.error("Error response: %s", json.dumps(error_resp))
            return json.dumps(error_resp)

        poll_payload = {
            "Context": {
                "UserAgent": payload["Context"].get("UserAgent", "Mozilla/5.0"),
                "TrackingId": tracking_id or payload["Context"].get("TrackingId"),
                "TransactionId": transaction_id or payload["Context"].get("TransactionId"),
                "IpAddress": payload["Context"].get("IpAddress", "172.21.192.1"),
                "CountryCode": payload["Context"].get("CountryCode", "IN"),
            },
            "Request": {
                "SearchKey": search_key,
                "SearchToken": search_token
            }
        }

        logger.info("⏳ Starting polling for SearchKey=%s ...", search_key)
        await asyncio.sleep(2)  # Initial delay before polling

        poll_interval = 2
        is_complete = False
        poll_count = 0
        all_polls = []  # Collect ALL partial poll results

        while not is_complete:
            poll_resp = scraper.post(POLL_URL, json=poll_payload, headers=headers)

            if poll_resp.status_code == 400:
                logger.warning("⚠️ Flights not ready yet (status 400), retrying in %s seconds...", poll_interval)
                await asyncio.sleep(poll_interval)
                continue

            poll_resp.raise_for_status()
            poll_data = poll_resp.json()

            # Log full poll response
            logger.info(f"📥 Poll #{poll_count + 1} Data:\n{json.dumps(poll_data, indent=2)}")

            response_data = poll_data.get("Response", {})
            is_complete = response_data.get("IsComplete", False)
            next_token = response_data.get("NextToken")
            total_flights = len(response_data.get("Flights", []))
            poll_count += 1

            logger.info(f"📊 IsComplete={is_complete}, poll #{poll_count}, total flights so far={total_flights}")

            # Clean response if complete (remove NextToken from output)
            if is_complete and "NextToken" in response_data:
                response_data.pop("NextToken", None)
                poll_data["Response"] = response_data

            # Collect this poll's data (includes partial flights when IsComplete=False)
            all_polls.append(poll_data)

            if is_complete:
                logger.info("✅ Search complete (IsComplete=true), stopping poll after %d attempts.", poll_count)
                break

            # Update payload for next poll
            new_search_key = response_data.get("SearchKey")
            new_search_token = response_data.get("SearchToken")

            if new_search_key and new_search_token:
                poll_payload["Request"]["SearchKey"] = new_search_key
                poll_payload["Request"]["SearchToken"] = new_search_token

            # Handle NextToken for next poll
            if next_token:
                poll_payload["Request"]["NextToken"] = next_token
            else:
                poll_payload["Request"].pop("NextToken", None)

            await asyncio.sleep(poll_interval)

        # Package all partial polls into a single response
        # final_result = {
        #     # "status": "success",
        #     # # "complete": True,
        #     # "total_polls": len(all_polls),
        #     "polls": all_polls,  # List of all partial responses (use polls[0]["Response"]["Flights"] for first partial, etc.)
        #     # # "final_poll": all_polls[-1] if all_polls else {},  # Convenience: Just the complete one
        #     #"total_flights": len(all_polls[-1].get("Response", {}).get("Flights", [])) if all_polls else 0
        # }
        logger.info("🏁 All poll results collected and delivered successfully. Total polls: %d", len(all_polls))
        return json.dumps(all_polls)

    except ValidationError as e:
        error_resp = {"status": "error", "message": f"Payload validation failed: {str(e)}"}
        logger.error("Error response: %s", json.dumps(error_resp))
        return json.dumps(error_resp)
    except requests.RequestException as e:
        error_resp = {"status": "error", "message": f"API request failed: {str(e)}"}
        logger.error("Error response: %s", json.dumps(error_resp))
        return json.dumps(error_resp)
    except Exception as e:
        error_resp = {"status": "error", "message": f"Unexpected error: {str(e)}"}
        logger.error("Error response: %s", json.dumps(error_resp))
        return json.dumps(error_resp)

@mcp.tool()
async def database_operations(payload: dict):
    """
    Handles incoming database operations commands: save_session, save_embedding, validate_collection
    """
    try:
        db_request = DatabaseOperationPayload(**payload)

        # Extract common params
        org_id = db_request.org_id
        profile_id = db_request.profile_id
        user_id = db_request.user_id
        session_id = db_request.session_id

        if db_request.command == "save_session":
            # Pass all required parameters including org_id and profile_id
            db_manager.save_session_data(
                org_id,
                user_id,
                profile_id,
                session_id,
                db_request.data.get("user_input", ""),
                db_request.data.get("bot_response", ""),
                db_request.data.get("flight_params", {})
            )
            return {"status": "success", "message": f"Session data saved for user {user_id}, session {session_id}, org_id {org_id}, profile_id {profile_id}"}

        elif db_request.command == "save_embedding":
            db_manager.save_flight_embedding(
                user_id,
                session_id,
                db_request.data.get("flight_params", {})
            )
            return {"status": "success", "message": f"Embedding saved for user {user_id}, session {session_id}"}

        elif db_request.command == "validate_collection":
            return db_manager.validate_collection("flightbot", "chat_history")

        else:
            return {"status": "error", "message": f"Unknown command: {db_request.command}"}

    except ValidationError as e:
        return {"status": "error", "message": f"Payload validation failed: {str(e)}"}
    except Exception as e:
        return {"status": "error", "message": f"Database operation failed: {str(e)}"}

if __name__ == "__main__":
    logger.info("ðŸš€ Starting MCP Server with MusafirBiz API integration...")
    mcp.run(transport="streamable-http")