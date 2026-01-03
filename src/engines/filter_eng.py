import os
import json
import logging
import warnings
from typing import Dict, List, Any, Union
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from datetime import datetime

# -------------------------------
# Setup logging and warnings
# -------------------------------
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------------------
# Load environment variables
# -------------------------------
load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    raise RuntimeError("Missing GOOGLE_API_KEY in .env")

# -------------------------------
# Initialize the LLM
# -------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    api_key=google_api_key,
)

# -------------------------------
# Normalize Data Function
# -------------------------------
def normalize_data(flights_data: Union[Dict, List[Dict]]) -> Dict:
    if isinstance(flights_data, dict):
        return flights_data
    elif isinstance(flights_data, list):
        if not flights_data:
            raise ValueError("Empty list provided for flights data")
        
        combined_response = {
            "Flights": [],
            "FareFamilies": [],
            "Airports": [],
            "Airlines": [],
        }
        
        airport_dict = {}
        airline_dict = {}
        
        last_context = flights_data[0].get("Context", {})
        for data in flights_data:
            if "Context" in data:
                last_context = data["Context"]
            
            if "Response" in data:
                resp = data["Response"]
                combined_response["Flights"].extend(resp.get("Flights", []))
                combined_response["FareFamilies"].extend(resp.get("FareFamilies", []))
                
                for airport in resp.get("Airports", []):
                    code = airport.get("Code")
                    if code and code not in airport_dict:
                        airport_dict[code] = airport
                
                for airline in resp.get("Airlines", []):
                    code = airline.get("Code")
                    if code and code not in airline_dict:
                        airline_dict[code] = airline
                
                # Overwrite metadata with latest
                for key in resp:
                    if key not in ["Flights", "FareFamilies", "Airports", "Airlines"]:
                        combined_response[key] = resp[key]
        
        combined_response["Airports"] = list(airport_dict.values())
        combined_response["Airlines"] = list(airline_dict.values())
        
        return {"Context": last_context, "Response": combined_response}
    else:
        raise ValueError("Invalid flights data type: must be dict or list of dicts")

# -------------------------------
# Filter Intent Extraction System
# -------------------------------
class FilterIntentExtractor:
    def __init__(self, llm):
        self.llm = llm
        self.intent_prompt = """
You are a Flight Filter Intent Extractor. Your job is to understand the user's request and extract specific filter conditions.

Analyze the user request and extract filter conditions in the following JSON format:
{
  "filters": [
    {
      "field": "field_name",
      "operator": "operator",
      "value": "value",
      "description": "human readable description",
      "apply_to_direction": "direction"  // Required: OUTBOUND or RETURN
    }
  ]
}

Common flight data fields and their paths:
- "TotalDuration": flight duration in minutes
- "MarketingAirlineCode": airline code
- "MarketingAirlineName": airline name  
- "DepartureDate": departure date (first segment of itinerary)
- "DepartureTime": departure time (first segment of itinerary, format: HH:MM:SS)
- "ArrivalDate": arrival date (last segment of itinerary)
- "ArrivalTime": arrival time (last segment of itinerary, format: HH:MM:SS)
- "StopOver": number of stops
- "TotalPrice": ticket price should be taken from PriceDetails
- "CabinClass": cabin class (Economy, Business, etc.)
- "TimeSlot": departure time slot (MORNING, MID_DAY, AFTERNOON, EVENING, NIGHT)
- "IsRefundable": whether the flight has refundable fare options (true/false)
- "TripDirection": itinerary trip direction (OUTBOUND, RETURN)
- "Layovers.City": layover city name

Operators:
- "=": equals
- "!=": not equals
- "contains": contains substring (case insensitive)
- "in": value in list
- ">": greater than
- "<": less than
- ">=": greater than or equal
- "<=": less than or equal

Instructions:
- Always include the 'apply_to_direction' field in every filter. Set it to 'RETURN' only when the user explicitly mentions 'return flights' or similar terms indicating the return itinerary. For all other cases, including when no direction is specified, set 'apply_to_direction' to 'OUTBOUND'.
- For time-related filters (e.g., TimeSlot, DepartureTime, ArrivalTime, DepartureDate, ArrivalDate), set 'apply_to_direction' to 'RETURN' only if the user explicitly specifies 'return' in the context of the filter. Otherwise, set it to 'OUTBOUND'.
- For time-related fields (DepartureTime, ArrivalTime), always format the value as HH:MM:SS (e.g., '20:45:00' for 8:45 PM). Convert AM/PM times to 24-hour format.
- If the user specifies a range for a field (e.g., from X to Y, between A and B), extract two separate filters: one with ">=" for the lower bound X/A and one with "<=" for the upper bound Y/B.
- Where the user mentions a layover city (e.g., 'layover in Delhi'), use the field 'Layovers.City' with the appropriate operator (e.g., 'contains' or '=') and set 'apply_to_direction' to 'OUTBOUND' unless 'return' is explicitly mentioned.
- Do not make assumptions about direction unless 'return' is explicitly stated in the request.
- Where the user is describing the same thing, no assumptions should be made.

Return ONLY the JSON, no explanations.
"""

    def extract_filters(self, user_request: str) -> List[Dict]:
        try:
            prompt = f"{self.intent_prompt}\n\nUser Request: {user_request}"
            response = self.llm.invoke(prompt)
            response_text = response.content.strip()
            
            # Clean response if wrapped in code blocks
            if response_text.startswith("```json"):
                response_text = response_text[8:-3].strip()
            elif response_text.startswith("```"):
                response_text = response_text[3:-3].strip()
            
            parsed = json.loads(response_text)
            return parsed.get("filters", [])
        except Exception as e:
            logger.error(f"Filter extraction failed: {e}")
            return []

# -------------------------------
# Flight Filtering Engine
# -------------------------------
class FlightFilterEngine:
    def __init__(self, flights_data: Dict = None):
        self.flights_data = flights_data
        self.fare_families = flights_data.get("Response", {}).get("FareFamilies", []) if flights_data else []
    
    def get_flight_refundable_status(self, flight: Dict) -> bool:
        """Check if a flight has any refundable fare options"""
        segment_refs = set()
        for itinerary in flight.get("Itineraries", []):
            for segment in itinerary.get("Segments", []):
                if segment.get("SegmentRefKey"):
                    segment_refs.add(segment["SegmentRefKey"])
        
        for fare_family in self.fare_families:
            ff_segment_refs = set(fare_family.get("SegmentRefs", []))
            if segment_refs & ff_segment_refs:
                if fare_family.get("IsRefundable", False):
                    return True
        return False
    
    def search_in_flight(self, flight: Dict, field: str, direction: str = None) -> Any:
        if field == "TotalPrice":
            return flight.get("PriceDetails", {}).get("TotalPrice")

        if field == "IsRefundable":
            return self.get_flight_refundable_status(flight)

        if field == "Layovers.City":
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                for layover in itinerary.get("Layovers", []):
                    city = layover.get("City")
                    if city:
                        values.append(city)
            return values if values else None

        # Handle departure-related fields (first segment)
        if field in ["DepartureDate", "DepartureTime"]:
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                segments = itinerary.get("Segments", [])
                if segments:
                    val = segments[0].get(field)  # First segment
                    if val is not None:
                        values.append(val)
            return values if values else None

        # Handle arrival-related fields (last segment)
        if field in ["ArrivalDate", "ArrivalTime"]:
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                segments = itinerary.get("Segments", [])
                if segments:
                    val = segments[-1].get(field)  # Last segment
                    if val is not None:
                        values.append(val)
            return values if values else None

        # Handle airline-related fields (first segment)
        if field in ["MarketingAirlineCode", "MarketingAirlineName"]:
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                segments = itinerary.get("Segments", [])
                if segments:
                    val = segments[0].get(field)  # First segment
                    if val is not None:
                        values.append(val)
            return values if values else None

        # Handle cabin class (first segment)
        if field == "CabinClass":
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                segments = itinerary.get("Segments", [])
                if segments:
                    val = segments[0].get(field)  # First segment
                    if val is not None:
                        values.append(val)
            return values if values else None

        if field == "TimeSlot":
            values = []
            for itinerary in flight.get("Itineraries", []):
                if direction and itinerary.get("TripDirection") != direction:
                    continue
                val = itinerary.get(field)
                if val is not None:
                    values.append(val)
            return values if values else None

        if field == "TripDirection":
            directions = []
            for itinerary in flight.get("Itineraries", []):
                td = itinerary.get("TripDirection")
                if td:
                    directions.append(td)
            return directions if directions else None

        if field in flight:
            return flight[field]

        for itinerary in flight.get("Itineraries", []):
            if direction and itinerary.get("TripDirection") != direction:
                continue
            if field in itinerary:
                return itinerary[field]

        for fare in flight.get("FareOptions", []):
            if field in fare:
                return fare[field]

        return None

    def normalize_text(self, text: str) -> str:
        if not isinstance(text, str):
            return str(text)
        normalized = text.lower()
        normalized = normalized.replace('_', ' ').replace('-', ' ').replace('.', ' ')
        normalized = ' '.join(normalized.split())
        return normalized

    def filter_flights(self, flights: List[Dict], filters: List[Dict]) -> List[Dict]:
        if not filters:
            return flights
        return [f for f in flights if all(self.apply_filter(f, cond) for cond in filters)]
    
    def parse_time_string(self, time_str: str):
        for fmt in ("%H:%M:%S", "%H:%M"):
            try:
                return datetime.strptime(time_str, fmt).time()
            except ValueError:
                continue
        return None
    
    def compare_times(self, actual_time_str, operator, expected_time_str):
        actual_time = self.parse_time_string(actual_time_str)
        expected_time = self.parse_time_string(expected_time_str)
        if actual_time is None or expected_time is None:
            return False
        if operator == "=":
            return actual_time == expected_time
        elif operator == "!=":
            return actual_time != expected_time
        elif operator == ">":
            return actual_time > expected_time
        elif operator == "<":
            return actual_time < expected_time
        elif operator == ">=":
            return actual_time >= expected_time
        elif operator == "<=":
            return actual_time <= expected_time
        return False

    def apply_filter(self, flight: Dict, filter_condition: Dict) -> bool:
        field = filter_condition["field"]
        operator = filter_condition["operator"]
        expected_value = filter_condition["value"]
        direction = filter_condition.get("apply_to_direction")

        actual_value = self.search_in_flight(flight, field, direction)
        if actual_value is None:
            return False

        if field == "TripDirection":
            if isinstance(actual_value, list):
                actual_values = [self.normalize_text(v) for v in actual_value]
                expected_norm = self.normalize_text(expected_value)
                if operator == "=":
                    return expected_norm in actual_values
                elif operator == "!=":
                    return expected_norm not in actual_values
                else:
                    return False

        if field == "IsRefundable":
            expected_value_str = str(expected_value).lower()
            if operator == "=":
                return actual_value == (expected_value_str == "true")
            elif operator == "!=":
                return actual_value != (expected_value_str == "true")

        if field in ["DepartureTime", "ArrivalTime"]:
            if isinstance(actual_value, list):
                return any(self.compare_times(v, operator, expected_value) for v in actual_value)
            else:
                return self.compare_times(actual_value, operator, expected_value)

        if isinstance(actual_value, list):
            actual_values = [self.normalize_text(v) for v in actual_value]
            expected_norm = self.normalize_text(expected_value)

            if operator == "=":
                return expected_norm in actual_values
            if operator == "!=":
                return expected_norm not in actual_values
            if operator == "contains":
                return any(expected_norm in v for v in actual_values)
            if operator == "in" and isinstance(expected_value, list):
                return any(self.normalize_text(val) in v for v in actual_values for val in expected_value)
            if operator in [">", "<", ">=", "<="]:
                try:
                    return any(eval(f"'{v}' {operator} '{expected_norm}'") for v in actual_values)
                except Exception:
                    return False
            return False

        try:
            actual_norm = self.normalize_text(actual_value)
            expected_norm = self.normalize_text(expected_value)
            if operator == "=":
                return actual_norm == expected_norm
            elif operator == "!=":
                return actual_norm != expected_norm
            elif operator == "contains":
                return expected_norm in actual_norm
            elif operator == "in":
                if isinstance(expected_value, list):
                    return any(self.normalize_text(val) in actual_norm for val in expected_value)
                else:
                    return expected_norm in actual_norm
            elif operator in [">", "<", ">=", "<="]:
                try:
                    return eval(f"{float(actual_value)} {operator} {float(expected_value)}")
                except Exception:
                    return False
            else:
                return False
        except Exception as e:
            logger.warning(f"Filter comparison failed for {field}: {e}")
            return False

# -------------------------------
# Smart Filtering Function
# -------------------------------
def smart_filter_flights(user_request: str, flights_data: Union[Dict, List[Dict]]) -> List[Dict]:
    flights_data = normalize_data(flights_data)
    
    logger.info("=== Starting Smart Flight Filtering ===")
    logger.info(f"User Request: {user_request}")
    
    all_flights = flights_data["Response"]["Flights"]
    logger.info(f"Total flights to filter: {len(all_flights)}")
    
    intent_extractor = FilterIntentExtractor(llm)
    filters = intent_extractor.extract_filters(user_request)
    
    logger.info(f"Extracted filters: {json.dumps(filters, indent=2)}")
    
    filter_engine = FlightFilterEngine(flights_data)
    filtered_flights = filter_engine.filter_flights(all_flights, filters)
    
    logger.info(f"Structured filtering found {len(filtered_flights)} flights")
    return filtered_flights

# -------------------------------
# Compile Final Response
# -------------------------------
def compile_final_response(original_data, filtered_flights):
    original_data = normalize_data(original_data)
    
    context = original_data.get("Context", {})
    response_metadata = original_data["Response"]
    search_key = response_metadata.get("SearchKey")
    search_token = response_metadata.get("SearchToken")
    is_complete = response_metadata.get("IsComplete", False)

    total_flights = len(filtered_flights)
    
    currency_code = None
    for flight in filtered_flights:
        for fare in flight.get("FareOptions", []):
            cc = fare.get("CurrencyCode")
            if cc:
                currency_code = cc
                break
        if currency_code:
            break
    if not currency_code:
        currency_code = response_metadata.get("CurrencyCode", "UNKNOWN")

    all_segment_refs, all_airport_codes, all_airline_codes = set(), set(), set()
    for flight in filtered_flights:
        for itinerary in flight.get("Itineraries", []):
            dep_code = itinerary.get("DepartureAirportCode")
            arr_code = itinerary.get("ArrivalAirportCode")
            if dep_code: all_airport_codes.add(dep_code)
            if arr_code: all_airport_codes.add(arr_code)
            for seg in itinerary.get("Segments", []):
                if seg.get("SegmentRefKey"): all_segment_refs.add(seg["SegmentRefKey"])
                if seg.get("DepartureAirportCode"): all_airport_codes.add(seg["DepartureAirportCode"])
                if seg.get("ArrivalAirportCode"): all_airport_codes.add(seg["ArrivalAirportCode"])
                if seg.get("MarketingAirlineCode"): all_airline_codes.add(seg["MarketingAirlineCode"])

    filtered_airports = [a for a in response_metadata.get("Airports", []) if a.get("Code") in all_airport_codes]
    filtered_airlines = [a for a in response_metadata.get("Airlines", []) if a.get("Code") in all_airline_codes]
    filtered_ff = [ff for ff in response_metadata.get("FareFamilies", []) if set(ff.get("SegmentRefs", [])) & all_segment_refs]

    return {
        "Context": context,
        "Response": {
            "SearchKey": search_key,
            "SearchToken": search_token,
            "IsComplete": is_complete,
            "Airports": filtered_airports,
            "Airlines": filtered_airlines,
            "Flights": filtered_flights,
            "FareFamilies": filtered_ff,
            "TotalFlights": total_flights,
            "CurrencyCode": currency_code,
        }
    }