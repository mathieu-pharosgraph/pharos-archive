# test_deepseek_response.py
from deepseek import DeepSeekAPI
from config_fundraising import load_config

def test_response_structure():
    config = load_config()
    client = DeepSeekAPI(api_key=config["DEEPSEEK_API_KEY"])
    
    print("=== TESTING DEEPSEEK RESPONSE STRUCTURE ===")
    
    # Test a simple call
    try:
        response = client.chat_completion(
            model=config["DEEPSEEK_MODEL"],
            messages=[{"role": "user", "content": "Hello, respond with a simple JSON: {'test': 'success'}"}]
        )
        
        print("Response:", response)
        print("Response type:", type(response))
        print("Response attributes:", [attr for attr in dir(response) if not attr.startswith('_')])
        
        # Try to access common structures
        if hasattr(response, 'choices'):
            print("Choices:", response.choices)
            if len(response.choices) > 0:
                print("First choice:", response.choices[0])
                print("First choice attributes:", [attr for attr in dir(response.choices[0]) if not attr.startswith('_')])
                
        if hasattr(response, 'output'):
            print("Output:", response.output)
            
    except Exception as e:
        print("Error:", e)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_response_structure()