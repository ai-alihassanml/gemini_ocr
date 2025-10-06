from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
import os
import json
import re
from typing import Dict, Any, Optional

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment variables")

genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.0-flash")


def extract_ocr_data(image_path: str) -> Dict[str, Any]:
    """
    Extract structured data from license/card images using Gemini OCR.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        Dict[str, Any]: Extracted data in JSON format
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        Exception: If OCR processing fails
    """
    try:
        # Validate image file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Open and validate image
        img = Image.open(image_path)
        
        # Enhanced prompt for better accuracy
        prompt = """
You are an expert OCR specialist. Analyze this document image carefully and extract ALL visible information with maximum accuracy.

CRITICAL INSTRUCTIONS:
1. Read EVERY word and number on the document carefully
2. For names: Extract the EXACT first name and last name as they appear on the document
3. Pay special attention to name fields - they are often labeled as "Name", "Full Name", "Given Name", "Family Name", "Surname", etc.
4. For dates: Extract in the exact format shown ( DD/MM/YYYY)
5. Look for all possible variations of field names
6. If you see multiple names, use the primary/legal name
7. Be extremely careful with character recognition - distinguish between similar characters (0/O, 1/I, 5/S, etc.)

Extract the information and return it in this EXACT JSON format:
{
  "license_number": "",
  "full_name": "",
  "date_of_birth": "",
  "license_profession": "",
  "address": "",
  "expiration_date": "",
  "state": "",
  "class": "",
  "first_name": "",
  "last_name": "",
  "country": "",
  "id_number": "",
  "issue_date": "",
  "gender": "",
  "confidence": 0.0,
  "detected_type": ""
}

IMPORTANT RULES:
- Fill ALL fields. Use "N/A" only if the field is genuinely not present on the document
- For first_name and last_name: Extract from the name field, splitting appropriately
- For full_name: Use the complete name as it appears on the document
- For confidence: Provide a score from 0.0 to 1.0 based on text clarity
- For detected_type: Specify the document type (e.g., "Driver's License", "ID Card", "Passport", etc.)
- Return ONLY valid JSON, no additional text or explanations
"""

        # Generate content using Gemini
        response = model.generate_content([prompt, img])
        
        # Extract JSON from response
        response_text = response.text.strip()
        
        # Try to find JSON in the response
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                extracted_data = json.loads(json_str)
                
                # Validate and clean the data
                extracted_data = _validate_and_clean_data(extracted_data)
                
                return extracted_data
            except json.JSONDecodeError as e:
                raise Exception(f"Failed to parse JSON response: {e}")
        else:
            raise Exception("No valid JSON found in response")
            
    except Exception as e:
        raise Exception(f"OCR processing failed: {str(e)}")


def _validate_and_clean_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and clean extracted data.
    
    Args:
        data (Dict[str, Any]): Raw extracted data
        
    Returns:
        Dict[str, Any]: Cleaned and validated data
    """
    # Ensure all required fields are present
    required_fields = [
        "license_number", "full_name", "date_of_birth", "license_profession",
        "address", "expiration_date", "state", "class", "first_name", 
        "last_name", "country", "id_number", "issue_date", "gender",
        "confidence", "detected_type"
    ]
    
    cleaned_data = {}
    for field in required_fields:
        if field in data:
            value = data[field]
            if value is None or value == "":
                cleaned_data[field] = "N/A"
            else:
                cleaned_data[field] = str(value).strip()
        else:
            cleaned_data[field] = "N/A"
    
    # Ensure confidence is a number
    try:
        cleaned_data["confidence"] = float(cleaned_data["confidence"])
    except (ValueError, TypeError):
        cleaned_data["confidence"] = 0.0
    
    return cleaned_data


# Example usage
if __name__ == "__main__":
    try:
        # Test with the existing image
        result = extract_ocr_data(input("Enter the image path: "))
        print("Extracted Data:")
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error: {e}")
