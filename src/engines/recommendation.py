from collections import Counter
from typing import Optional, List, Dict, Any, Tuple
import re
import logging
import time

logger = logging.getLogger(__name__)

class FlightRecommendation:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.session_opt_outs = set()
        self.user_sessions_cache = {}
        self.cache_ttl = 300  # cache TTL in seconds
        self.last_cache_time = {}

    def _get_profile_sessions(self, user_id: str, profile_id: str) -> List[Dict[str, Any]]:
        current_time = time.time()

        # Use cache if valid
        cache_key = (user_id, profile_id)
        last_time = self.last_cache_time.get(cache_key, 0)
        if cache_key in self.user_sessions_cache and current_time - last_time < self.cache_ttl:
            logger.debug(f"Using cached sessions for user {user_id} profile {profile_id}")
            return self.user_sessions_cache[cache_key]

        # Otherwise fetch fresh sessions
        try:
            user_doc = self.db_manager.chat_history.find_one({"user_id": user_id})
            if not user_doc:
                return []
            profiles = user_doc.get("profiles", [])
            for profile in profiles:
                if profile.get("profile_id") == profile_id:
                    sessions = profile.get("sessions", [])
                    self.user_sessions_cache[cache_key] = sessions
                    self.last_cache_time[cache_key] = current_time
                    return sessions
            return []
        except Exception as e:
            logger.error(f"Error fetching profile sessions: {e}")
            return []

    def _is_greeting(self, user_input: str) -> bool:
        patterns = [r'\b(hello|hi|hey|good morning|good afternoon|good evening|greetings)\b']
        return any(re.search(pattern, user_input.lower(), re.IGNORECASE) for pattern in patterns)

    def _is_confirmation(self, user_input: str) -> bool:
        if not user_input:
            return False
        patterns = [r'\b(yes|yeah|yep|sure|ok|okay|correct|right|proceed|confirm)\b', r'\b(sounds good|looks good|that works|perfect)\b']
        return any(re.search(pattern, user_input.lower(), re.IGNORECASE) for pattern in patterns)

    def _is_rejection(self, user_input: str) -> bool:
        if not user_input:
            return False
        patterns = [r'\b(no|nope|not|don\'t|do not|different|other|another)\b', r'\b(wrong|incorrect|not right|not correct)\b']
        return any(re.search(pattern, user_input.lower(), re.IGNORECASE) for pattern in patterns)

    def _is_opt_out_request(self, user_input: str) -> bool:
        if not user_input:
            return False
        patterns = [r'\b(don\'t recommend|no recommendation|stop recommending|no suggestions)\b', r'\b(I\'ll decide|let me choose|no help needed)\b']
        return any(re.search(pattern, user_input.lower(), re.IGNORECASE) for pattern in patterns)

    def _recommend_most_frequent_field(self, user_id: str, profile_id: str, field: str, default=None) -> Optional[str]:
        counter = Counter()
        sessions = self._get_profile_sessions(user_id, profile_id)
        for s in sessions:
            params = s.get("flight_params", {})
            val = params.get(field)
            if val:
                clean = re.sub(r'\s*\([^)]*\)\s*', '', val).strip().title()
                counter[clean] += 1
        most_common = counter.most_common(1)
        if most_common:
            return most_common[0][0]
        return default

    def recommend_top_departure_and_destination(self, user_id: str, profile_id: str) -> Tuple[Optional[str], Optional[str]]:
        dep = self._recommend_most_frequent_field(user_id, profile_id, "departure_city")
        dest = self._recommend_most_frequent_field(user_id, profile_id, "destination_city")
        return dep, dest

    def recommend_most_frequent_flight_type(self, user_id: str, profile_id: str) -> Optional[str]:
        return self._recommend_most_frequent_field(user_id, profile_id, "flight_type")

    def recommend_most_frequent_class(self, user_id: str, profile_id: str) -> Optional[str]:
        return self._recommend_most_frequent_field(user_id, profile_id, "class")

    def get_next_missing_field(self, current_params):
        field_order = ["departure_city", "destination_city", "flight_type", "class"]
        for field in field_order:
            if not current_params.get(field):
                return field
        return None

    def get_personalized_suggestions(self, user_id: str, profile_id: str, current_params: Dict[str, Any],
                                    user_input: str = "", session_id: str = "default") -> Dict[str, Any]:
        logger.info(f"Generating suggestions for user_id: {user_id}, profile_id: {profile_id}, params: {current_params}, input: {user_input}")
        suggestion = {"text": "", "candidate": {}, "priority": "none"}

        if self._is_opt_out_request(user_input):
            self.session_opt_outs.add(session_id)
            suggestion["text"] = "I'll stop making recommendations. Feel free to provide your flight details manually."
            return suggestion

        if session_id in self.session_opt_outs:
            return suggestion

        if self._is_greeting(user_input):
            return suggestion

        departure_given = bool(current_params.get("departure_city"))
        destination_given = bool(current_params.get("destination_city"))

        # Recommend both cities if none given
        if not departure_given and not destination_given:
            dep, dest = self.recommend_top_departure_and_destination(user_id, profile_id)
            if dep and dest:
                suggestion["text"] = f"Based on your travel history, you often fly from {dep} to {dest}. Would you like to search for this route?"
                suggestion["candidate"] = {"departure_city": dep, "destination_city": dest}
                suggestion["priority"] = "high"
                logger.info(f"Returning suggestion: {suggestion}")
                return suggestion

        # Recommend departure city if missing
        if not departure_given:
            dep = self._recommend_most_frequent_field(user_id, profile_id, "departure_city")
            if dep:
                suggestion["text"] = f"You usually depart from {dep}. Is this your departure city?"
                suggestion["candidate"] = {"departure_city": dep}
                suggestion["priority"] = "high"
                logger.info(f"Returning suggestion: {suggestion}")
                return suggestion

        # Recommend destination city if missing
        if not destination_given:
            dest = self._recommend_most_frequent_field(user_id, profile_id, "destination_city")
            if dest:
                suggestion["text"] = f"You often travel to {dest}. Is this your destination?"
                suggestion["candidate"] = {"destination_city": dest}
                suggestion["priority"] = "high"
                logger.info(f"Returning suggestion: {suggestion}")
                return suggestion

        # Recommend flight type if missing
        if not current_params.get("flight_type"):
            ftype = self.recommend_most_frequent_flight_type(user_id, profile_id)
            if ftype:
                suggestion["text"] = f"You usually book {ftype.lower()} flights. Should I search for {ftype.lower()} flights?"
                suggestion["candidate"] = {"flight_type": ftype}
                suggestion["priority"] = "medium"
                logger.info(f"Returning suggestion: {suggestion}")
                return suggestion

        # Recommend class if missing
        if not current_params.get("class"):
            fclass = self.recommend_most_frequent_class(user_id, profile_id)
            if fclass:
                suggestion["text"] = f"You typically prefer {fclass.lower()} class. Would you like {fclass.lower()} class for this trip?"
                suggestion["candidate"] = {"class": fclass}
                suggestion["priority"] = "medium"
                logger.info(f"Returning suggestion: {suggestion}")
                return suggestion

        logger.info(f"Returning suggestion: {suggestion}")
        return suggestion

    def clear_session_opt_out(self, session_id: str):
        self.session_opt_outs.discard(session_id)