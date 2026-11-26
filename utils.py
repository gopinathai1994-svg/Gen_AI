from collections import defaultdict
import json
import os
from pathlib import Path
import random
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError, ClientError

# .env file load panrom
load_dotenv()
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY kidaikkavillai. .env file-ah check pannunga.")

DEFAULT_MODEL = "gemini-3.6-flash"
FALLBACK_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

client = genai.Client(api_key=GEMINI_API_KEY)

BASE_DIR = Path(__file__).resolve().parent
products_file = str(BASE_DIR / "products.json") if (BASE_DIR / "products.json").exists() else "products.json"
categories_file = str(BASE_DIR / "categories.json") if (BASE_DIR / "categories.json").exists() else "categories.json"

delimiter = "####"

step_2_system_message_content = f"""
You will be provided with customer service a conversation. \
The most recent user query will be delimited with \
{delimiter} characters.
Output a python list of objects, where each object has \
the following format:
    'category': <one of Computers and Laptops, \
    Smartphones and Accessories, \
    Televisions and Home Theater Systems, \
    Gaming Consoles and Accessories, 
    Audio Equipment, Cameras and Camcorders>,
OR
    'products': <a list of products that must \
    be found in the allowed products below>

Where the categories and products must be found in \
the customer service query.
If a product is mentioned, it must be associated with \
the correct category in the allowed products list below.
If no products or categories are found, output an \
empty list.
Only list products and categories that have not already \
been mentioned and discussed in the earlier parts of \
the conversation.

Allowed products: 

Computers and Laptops category:
TechPro Ultrabook
BlueWave Gaming Laptop
PowerLite Convertible
TechPro Desktop
BlueWave Chromebook

Smartphones and Accessories category:
SmartX ProPhone
MobiTech PowerCase
SmartX MiniPhone
MobiTech Wireless Charger
SmartX EarBuds

Televisions and Home Theater Systems category:
CineView 4K TV
SoundMax Home Theater
CineView 8K TV
SoundMax Soundbar
CineView OLED TV

Gaming Consoles and Accessories category:
GameSphere X
ProGamer Controller
GameSphere Y
ProGamer Racing Wheel
GameSphere VR Headset

Audio Equipment category:
AudioPhonic Noise-Canceling Headphones
WaveSound Bluetooth Speaker
AudioPhonic True Wireless Earbuds
WaveSound Soundbar
AudioPhonic Turntable

Cameras and Camcorders category:
FotoSnap DSLR Camera
ActionCam 4K
FotoSnap Mirrorless Camera
ZoomMaster Camcorder
FotoSnap Instant Camera

Only output the list of objects, with nothing else.
"""

step_2_system_message = {"role": "system", "content": step_2_system_message_content}

step_4_system_message_content = """
    You are a customer service assistant for a large electronic store. \
    Respond in a friendly and helpful tone, with VERY concise answers. \
    Make sure to ask the user relevant follow-up questions.
"""

step_4_system_message = {"role": "system", "content": step_4_system_message_content}

step_6_system_message_content = """
    You are an assistant that evaluates whether \
    customer service agent responses sufficiently \
    answer customer questions, and also validates that \
    all the facts the assistant cites from the product \
    information are correct.
    The conversation history, product information, user and customer \
    service agent messages will be delimited by \
    3 backticks, i.e. ```.
    Respond with a Y or N character, with no punctuation:
    Y - if the output sufficiently answers the question \
    AND the response correctly uses product information
    N - otherwise

    Output a single letter only.
"""

step_6_system_message = {"role": "system", "content": step_6_system_message_content}


def _convert_messages_to_gemini(messages):
    """
    OpenAI-style messages list-ah Gemini system_instruction matrum contents-ah maathum.
    """
    system_parts = []
    contents = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            system_parts.append(content)
        elif role == "assistant":
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=content)],
                )
            )
        else:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=content)],
                )
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def get_completion_from_messages(
    messages,
    model=DEFAULT_MODEL,
    temperature=0,
    max_tokens=1500,
    max_retries=5,
    base_delay=1.5,
    use_fallback=True,
):
    """
    503 UNAVAILABLE / 429 / temporary errors vandha automatic retry + fallback model use pannum.
    """
    system_instruction, contents = _convert_messages_to_gemini(messages)

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    models_to_try = [model]
    if use_fallback:
        for fb in FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

    last_error = None

    for current_model in models_to_try:
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                if response and response.text:
                    return response.text
                raise RuntimeError(f"Empty response received from model '{current_model}'.")

            except ServerError as e:
                # 503 UNAVAILABLE, 500, 502, 504
                last_error = e
                sleep_time = (base_delay * (2 ** (attempt - 1))) + random.uniform(0.2, 0.8)
                print(
                    f"[Retry {attempt}/{max_retries}] ServerError ({getattr(e, 'code', '503')}) on '{current_model}'. "
                    f"Waiting {sleep_time:.2f}s..."
                )
                time.sleep(sleep_time)

            except ClientError as e:
                last_error = e
                code = getattr(e, "code", None)
                if code == 429:
                    sleep_time = (base_delay * (2 ** (attempt - 1))) + random.uniform(0.5, 1.2)
                    print(
                        f"[Retry {attempt}/{max_retries}] Rate limit (429) on '{current_model}'. "
                        f"Waiting {sleep_time:.2f}s..."
                    )
                    time.sleep(sleep_time)
                else:
                    # 400 / 401 / 403 / 404 maari client errors-ku retry panna vendam
                    raise

            except Exception as e:
                last_error = e
                sleep_time = (base_delay * (2 ** (attempt - 1))) + random.uniform(0.2, 0.6)
                print(
                    f"[Retry {attempt}/{max_retries}] Temporary error on '{current_model}': {e}. "
                    f"Waiting {sleep_time:.2f}s..."
                )
                time.sleep(sleep_time)

        print(f"Model '{current_model}' retries mudinjidhu. Next model try panrom...")

    raise RuntimeError(f"All retry attempts failed across models {models_to_try}. Last error: {last_error}")


def create_categories():
    categories_dict = {
        "Billing": [
            "Unsubscribe or upgrade",
            "Add a payment method",
            "Explanation for charge",
            "Dispute a charge",
        ],
        "Technical Support": [
            "General troubleshooting",
            "Device compatibility",
            "Software updates",
        ],
        "Account Management": [
            "Password reset",
            "Update personal information",
            "Close account",
            "Account security",
        ],
        "General Inquiry": [
            "Product information",
            "Pricing",
            "Feedback",
            "Speak to a human",
        ],
    }

    with open(categories_file, "w", encoding="utf-8") as file:
        json.dump(categories_dict, file, indent=4)

    return categories_dict


def get_categories():
    with open(categories_file, "r", encoding="utf-8") as file:
        return json.load(file)


def get_products():
    with open(products_file, "r", encoding="utf-8") as file:
        return json.load(file)


def get_product_list():
    products = get_products()
    return list(products.keys())


def get_products_and_category():
    predefined_categories = [
        "Computers and Laptops",
        "Smartphones and Accessories",
        "Televisions and Home Theater Systems",
        "Gaming Consoles and Accessories",
        "Audio Equipment",
        "Cameras and Camcorders",
    ]

    try:
        products = get_products()
        if not isinstance(products, dict):
            raise ValueError("get_products() did not return a valid dictionary.")

        products_by_category = defaultdict(list)

        for product_name, product_info in products.items():
            category = product_info.get("category")
            if category:
                products_by_category[category].append(product_name)

        for category in predefined_categories:
            if category not in products_by_category:
                products_by_category[category] = []

        return dict(products_by_category)

    except Exception as e:
        print(f"Error in get_products_and_category: {e}")
        return {category: [] for category in predefined_categories}


get_products_and_categorys = get_products_and_category


def find_category_and_product(user_input, products_and_category):
    delimiter = "####"
    system_message = f"""
    You will be provided with customer service queries. \
    The customer service query will be delimited with {delimiter} characters.
    Output a python list of JSON objects, where each object has the following format:
        "category": <one of Computers and Laptops, Smartphones and Accessories, Televisions and Home Theater Systems, \
    Gaming Consoles and Accessories, Audio Equipment, Cameras and Camcorders>,
    OR
        "products": <a list of products that must be found in the allowed products below>

    Where the categories and products must be found in the customer service query.
    If a product is mentioned, it must be associated with the correct category in the allowed products list below.
    If no products or categories are found, output an empty list.

    The allowed products are provided in JSON format.
    The keys of each item represent the category.
    The values of each item are a list of products that are within that category.
    Allowed products: {products_and_category}
    """
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"{delimiter}{user_input}{delimiter}"},
    ]
    return get_completion_from_messages(messages)


def find_category_and_product_only(user_input, products_and_category):
    delimiter = "####"
    system_message = f"""
    You will be provided with customer service queries. \
    The query will be enclosed within {delimiter} characters.
    
    Extract both category and products from the query.
    
    **Output Format:**
    A JSON list of objects where each object has:
    - "category": (one of the predefined categories)
    - "products": (a list of extracted product names from the predefined list)

    **Rules:**
    - If a category is mentioned but no products, return an empty product list for that category.
    - If a product is mentioned, ensure it's mapped to the correct category.
    - If no relevant information is found, return an empty list `[]`.
    
    **Predefined Categories & Products:**
    {json.dumps(products_and_category, indent=4)}
    
    Only return the JSON list. No extra text.
    """
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"{delimiter}{user_input}{delimiter}"},
    ]
    return get_completion_from_messages(messages)


def get_products_from_query(user_msg):
    products_and_category = get_products_and_category()
    return find_category_and_product(user_msg, products_and_category)


def get_product_by_name(name):
    products = get_products()
    return products.get(name, None)


def get_products_by_category(category):
    products = get_products()
    return [product for product in products.values() if product.get("category") == category]


def get_mentioned_product_info(data_list):
    product_info_l = []
    if not data_list:
        return product_info_l

    for data in data_list:
        try:
            if "products" in data:
                for product_name in data["products"]:
                    product = get_product_by_name(product_name)
                    if product:
                        product_info_l.append(product)
                    else:
                        print(f"Error: Product '{product_name}' not found")
            elif "category" in data:
                category_products = get_products_by_category(data["category"])
                product_info_l.extend(category_products)
            else:
                print("Error: Invalid object format")
        except Exception as e:
            print(f"Error: {e}")

    return product_info_l


def read_string_to_list(input_string):
    if not input_string:
        return []

    cleaned = input_string.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            return json.loads(cleaned.replace("'", '"'))
        except json.JSONDecodeError:
            print("Error: Invalid JSON string")
            return []


read_string_to_lists = read_string_to_list


def generate_output_string(data_list):
    output_string = ""
    if not data_list:
        return output_string

    for data in data_list:
        try:
            if "products" in data:
                for product_name in data["products"]:
                    product = get_product_by_name(product_name)
                    if product:
                        output_string += json.dumps(product, indent=4) + "\n"
                    else:
                        print(f"Error: Product '{product_name}' not found")
            elif "category" in data:
                category_products = get_products_by_category(data["category"])
                for product in category_products:
                    output_string += json.dumps(product, indent=4) + "\n"
            else:
                print("Error: Invalid object format")
        except Exception as e:
            print(f"Error: {e}")

    return output_string


def answer_user_msg(user_msg, product_info):
    system_message = """
    You are a customer service assistant for a large electronic store. \
    Respond in a friendly and helpful tone, with concise answers. \
    Make sure to ask the user relevant follow up questions.
    """
    delimiter = "####"
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": f"{delimiter}{user_msg}{delimiter}"},
        {"role": "assistant", "content": f"Relevant product information:\n{product_info}"},
    ]
    return get_completion_from_messages(messages)


def create_products():
    products = get_products() if os.path.exists(products_file) else {}
    with open(products_file, "w", encoding="utf-8") as file:
        json.dump(products, file, indent=4)
    return products