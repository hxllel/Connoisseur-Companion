from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from pydantic import BaseModel, Field, ValidationError
from typing import List, Optional
import json
import os
import shutil
import io
import unittest
from unittest.mock import patch

FILEPATH = 'structured_restaurant_data.json'
BACKUP_PATH = 'structured_restaurant_data.json.bak'
EXAMPLE_RESTAURANT_PARAGRAPH = 'Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, **casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** rating, it captures the salt-air energy of the coast through its signature beer-battered snapper tacos and zesty octopus ceviche, making it a premier spot for open-air dining near the pier. Price range: '
EXAMPLE_OUTPUT = """
    {
    "name": "Mar de Cortez",
    "location": "Santa Monica",
    "type": "casual taqueria",
    "food_style": "Baja-style seafood",
    "rating": 4.2,
    "price_range": 1,
    "signatures": [
        "beer-battered snapper tacos",
        "zesty octopus ceviche"
    ],
    "vibe": "salt-air energy",
    "environment": "a premier sun-drenched spot for open-air dining near the pier.",
    "shortcomings": []
    }
"""

class Restaurant(BaseModel):
    name: str
    location: str
    type: str
    food_style: str
    rating: Optional[float] = None
    price_range: Optional[int] = None
    signatures: List[str] = Field(default_factory=list)
    vibe: Optional[str] = None
    environment: str
    shortcomings: List[str] = Field(default_factory=list)


def save_data(data, file_path):
    """
    Save the restaurant records to the JSON data file.

    Parameters:
        data: List of restaurant records
        file_path: Path to the JSON data file
    """
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

def show_restaurant_card(res, index):
    """
    Display one restaurant record in a readable format.

    Parameters:
        res: List of restaurant records
        index: Index of the record to display
    """
    if not isinstance(res, list) or not (0 <= index < len(res)):
        print("Invalid index.")
        return

    record = res[index]

    print("\n--- Restaurant Details ---")

    if isinstance(record, dict):
        for key, value in record.items():
            print(f"{key}: {value}")
    else:
        print(record)

    print("--------------------------")

#Update your restaurant_data_structure_prompt_generation
def restaurant_data_structure_prompt_generation(restaurant_paragraph, id):
    base_system_msg = f"""
    You are an helpful assistant and you are an expert in restaurants and food
    """
    
    base_user_prompt = f"""
    Task:
    I need you to structure the information of the restaurant in a procesable json, using all the charactheristics of the restaurant that is provided to you, you have
    an example of how the output looks like

    Restaurant description:
    {restaurant_paragraph}

    Example:
    Input Restaurant Description: {EXAMPLE_RESTAURANT_PARAGRAPH}
    Output:
    {EXAMPLE_OUTPUT}
    i need that the id of the data is this one {id}
    """
    return base_system_msg, base_user_prompt

# Might need to explain why we are using granite here (cheap)
def llm_model(system_msg, prompt_txt):
    #system_msg: the system message given to the LLM
    #prompt_txt: the user prompt
    
    model_id = "ibm/granite-4-h-small"

    project_id="skills-network"

    credentials = Credentials(
                    url = "https://us-south.ml.cloud.ibm.com"
                    )

    ### 1.1: Define the model by ModelInference
    model = ModelInference(
        model_id=model_id,
        credentials=credentials,
        project_id=project_id
    )

    ### 1.2: Define the messages
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt_txt},
    ]

    ### 1.3: Get the final response output and return it
    response = model.chat(messages=messages)
    output_text = response["choices"][0]["message"]["content"]
    
    return output_text


def JSON_auto_repair_prompts(candidate_json_output, error_message):
    auto_repair_system_msg = """
    you are an expert in json structure
    """
    auto_repair_prompt = f"""
    your duty is to fix the schema that is provided to you into a valid json schema, it has to be correct, otherwise, fix it.
    this is the candidate schema:
    {candidate_json_output}

    here is the correct schema that needs to imitate {EXAMPLE_OUTPUT},
    
    also, the error that you need to fix is this one: {error_message}, the fields on the new JSON has to be the same fields that are in the example, no more, no less, just the same fields and information
    also, i do not need you to add any note besides the json schema, just return the schema without comments or anything like that"""
    return auto_repair_system_msg, auto_repair_prompt

def load_data(file_path):
    """Load restaurant data from a JSON file."""
    if not os.path.exists(file_path):
        return []

    with open(file_path, "r", encoding="utf-8") as file:
        try:
            data = json.load(file)
        except json.JSONDecodeError:
            return []

    return data if isinstance(data, list) else []


def new_data_entry_process(paragraph, itemId):
    base_system_msg, base_user_prompt = restaurant_data_structure_prompt_generation(
        restaurant_paragraph=paragraph,
        id=itemId,
    )

    candidate_json_output = llm_model(system_msg=base_system_msg, prompt_txt=base_user_prompt)

    while True:
        try:
            restaurant_data = Restaurant.model_validate_json(candidate_json_output)
            print(f"Success! Validated: {restaurant_data.name}")
            return json.loads(candidate_json_output)
        except ValidationError as exc:
            print("Validation failed, trying again")
            auto_repair_msg, auto_repair_prompt = JSON_auto_repair_prompts(candidate_json_output, exc)
            candidate_json_output = llm_model(system_msg=auto_repair_msg, prompt_txt=auto_repair_prompt)


def manage_restaurants(file_path, backup_path):
    while True:
        data = load_data(file_path)
        print(f"\n🏨 RESTAURANT DATABASE | Records: {len(data)}")
        print("1. Browse All (Names)")
        print("2. View Detailed Record")
        print("3. Add New Restaurant")
        print("4. Edit Restaurant Info")
        print("5. Delete Restaurant")
        print("6. Exit")

        choice = input("\nAction: ")

        if choice == '1':
            print("\n--- Current Listings ---")
            for index, record in enumerate(data):
                name = record.get("name", "Unnamed restaurant") if isinstance(record, dict) else str(record)
                print(f"{index}. {name}")

        elif choice == '2':
            try:
                index = int(input("\nIndex of the record to consult: "))
            except ValueError:
                print("Invalid index")
                continue

            if 0 <= index < len(data):
                show_restaurant_card(data, index)
            else:
                print("Invalid index")

        elif choice in ['3', '4', '5']:
            print("\n❗ SECURITY WARNING: You are entering write-mode.")
            print("Changes will be saved to the database immediately.")
            confirm = input("Are you sure? (type 'yes' to proceed): ").lower()
            if confirm != 'yes':
                print("Operation cancelled.")
                continue

            if choice == '3':
                item_id = 1000000 + len(data) + 1
                description = input("\nDescribe the restaurant: ")
                result = new_data_entry_process(description, item_id)
                if isinstance(result, dict):
                    data.append(result)
                    save_data(data, file_path)
                    print("✅ Restaurant added.")
                else:
                    print("❌ Restaurant data could not be created.")

            elif choice == '4':
                try:
                    index = int(input("\nIndex of the object: "))
                except ValueError:
                    print("Invalid index.")
                    continue

                if not isinstance(data, list) or not (0 <= index < len(data)):
                    print("Invalid index.")
                    continue

                record = data[index]
                if isinstance(record, dict):
                    for key, value in list(record.items()):
                        new_value = input(f"\nIngrese nuevo valor para '{key}' (presione enter para dejarlo igual): ")
                        if new_value.strip() != "":
                            record[key] = new_value

                save_data(data, file_path)

            elif choice == '5':
                try:
                    index = int(input("\nIndex of the record: "))
                except ValueError:
                    print("Invalid index")
                    continue

                if 0 <= index < len(data):
                    data.pop(index)
                    save_data(data, file_path)
                    print("✅ Restaurant removed.")
                else:
                    print("Invalid index")

        elif choice == '6':
            break
        else:
            print("Invalid input.")


class TestRestaurantDatabase(unittest.TestCase):
    def setUp(self):
        """Create a temporary clean database for testing."""
        self.test_file = 'structured_restaurant_data_unit_test.json'
        self.test_file_backup = 'structured_restaurant_data_unit_test.json.bak'
        self.initial_data = [{"name": "Test Cafe", "location": "Test City"}]
        with open(self.test_file, 'w') as f:
            json.dump(self.initial_data, f)

    def tearDown(self):
        """Clean up the test file after tests."""
        if os.path.exists(self.test_file):
            os.remove(self.test_file)
        if os.path.exists(self.test_file_backup):
            os.remove(self.test_file_backup)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_add_and_delete_restaurant_success(self, mock_stdout, mock_input):
        """
        Test Scenario: Add a new restaurant.
        Inputs: '3' (Add), 'yes' (Confirm), 'New Burger Joint', '6' (Exit)
        """
        # We mock the sequence of user inputs
        mock_restaurant = 'The Copper Sprout is a high-concept, Modern Appalachian farm-to-table destination that blends an industrial-chic aesthetic with rustic forest charm, featuring reclaimed wood and amber lighting to create a sophisticated yet cozy vibe. Priced in the $$ category, the menu celebrates seasonal foraging and local heritage, headlined by signature dishes like Cast-Iron Smoked Trout with pickled fiddlehead ferns and hand-foraged Wild Mushroom Risotto with aged goat cheese. The experience is designed to be intimate and earthy, making it a premier spot for those seeking high-quality, smokehouse-influenced cuisine in a refined, atmospheric setting.'
        mock_input.side_effect = ['3', 'yes', mock_restaurant, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 2)
        self.assertIn("✅ Restaurant added.", mock_stdout.getvalue())

        mock_input.side_effect = ['5', 'yes', 1, '6']
        
        # Run the app
        try:
            manage_restaurants(self.test_file, self.test_file_backup)
        except SystemExit:
            pass # Handle exit if your script uses sys.exit()

        # Check if the data was actually saved
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        print(data)
        self.assertEqual(len(data), 1)

    @patch('builtins.input')
    @patch('sys.stdout', new_callable=io.StringIO)
    def test_delete_security_cancel(self, mock_stdout, mock_input):
        """
        Test Scenario: Try to delete but say 'no' to security warning.
        Inputs: '5' (Delete), 'no' (Cancel), '6' (Exit)
        """
        mock_input.side_effect = ['5', 'no', '6']
        
        manage_restaurants(self.test_file, self.test_file_backup)
        
        with open(self.test_file, 'r') as f:
            data = json.load(f)
        
        self.assertEqual(len(data), 1)  # Data should remain unchanged
        self.assertIn("Operation cancelled.", mock_stdout.getvalue())


if __name__ == "__main__":
    unittest.main()  # Unit Test
    # manage_restaurants(FILEPATH, BACKUP_PATH)  # Actual UI Call

