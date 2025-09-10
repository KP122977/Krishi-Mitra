import pandas as pd
import os
import numpy as np
import pickle
from PIL import Image
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser
from tensorflow.keras.models import load_model
import requests
from rest_framework.decorators import api_view
from rest_framework.response import Response
from dotenv import load_dotenv






BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'ml_utils', 'plant_cnn_model.h5')
LABEL_MAP_PATH = os.path.join(os.path.dirname(__file__), 'ml_utils', 'label_map.pkl')

# Load model and label map once
model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, 'rb') as f:
    label_map = pickle.load(f)
reverse_label_map = {v: k for k, v in label_map.items()}

def predict_plant_disease(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        print("Running model prediction...")
        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        predicted_label = reverse_label_map[predicted_class]
        confidence = float(np.max(predictions))

        print(f"Prediction: {predicted_label}, Confidence: {confidence}")
        return predicted_label, confidence

    except Exception as e:
        print(f"Prediction failed: {str(e)}")
        raise

class PlantDiseasePredictView(APIView):
    parser_classes = [MultiPartParser]

    def post(self, request):
        try:
            image_file = request.FILES.get("image")
            if not image_file:
                return Response({"error": "No image file provided"}, status=400)

            image_path = os.path.join(BASE_DIR, "temp_img.jpg")
            with open(image_path, "wb") as f:
                for chunk in image_file.chunks():
                    f.write(chunk)

            predicted_label, confidence = predict_plant_disease(image_path)
            os.remove(image_path)

            return Response({
                "prediction": predicted_label,
                "confidence": round(confidence * 100, 2)
            }, status=200)

        except Exception as e:
            return Response({
                "error": f"Prediction failed: {str(e)}"
            }, status=500)

# ===== View: Analyze Soil Health =====

class SoilHealthAnalyzeView(APIView):
    parser_classes = [MultiPartParser]

    def post(self, request):
        csv_file = request.FILES.get("csv_file")
        if not csv_file:
            return Response({"error": "CSV file not provided"}, status=400)

        try:
            results = analyze_soil_csv(csv_file)

            # Print for debugging purposes
            print("ANALYSIS RESULT:", results)

            # If analysis returned an error, pass it through
            if isinstance(results, dict) and results.get("status") == "error":
                return Response(results, status=400)

            # Ensure result is in list format for frontend .map() usage
            if isinstance(results, dict):
                results = [results]

            return Response({"analysis": results})

        except Exception as e:
            return Response({"error": f"Analysis failed: {str(e)}"}, status=500)




def analyze_soil_csv(csv_file):
    try:
        # Load CSV into pandas DataFrame
        df = pd.read_csv(csv_file)

        print("🔍 Raw DataFrame loaded:")
        print(df.head())

        # Clean up column names (remove whitespace, standardize)
        df.columns = df.columns.str.strip()
        print("🧼 Cleaned columns:", df.columns.tolist())

        # Required columns
        required_columns = ['N', 'P', 'K', 'ph', 'Moisture']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            return [{
                "status": "error",
                "message": f"CSV must contain columns: {', '.join(missing_columns)}"
            }]

        # Drop rows with missing required values
        df = df.dropna(subset=required_columns)

        if df.empty:
            return [{
                "status": "error",
                "message": "No valid data in CSV."
            }]

        # Convert to float safely
        for col in required_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        # Drop any rows that became NaN after conversion
        df = df.dropna(subset=required_columns)

        if df.empty:
            return [{
                "status": "error",
                "message": "All rows have invalid values after type conversion."
            }]

        # Calculate averages
        avg_n = round(df['N'].mean(), 2)
        avg_p = round(df['P'].mean(), 2)
        avg_k = round(df['K'].mean(), 2)
        avg_ph = round(df['ph'].mean(), 2)
        avg_moisture = round(df['Moisture'].mean(), 2)

        print("📊 Averages - N:", avg_n, "P:", avg_p, "K:", avg_k, "pH:", avg_ph, "Moisture:", avg_moisture)

        # 🧪 Nutrient suggestions
        def nutrient_suggestion(val):
            if val < 40:
                return "Low 📉"
            elif val > 80:
                return "High 🚀"
            else:
                return "Optimal 🌱"

        n_status = nutrient_suggestion(avg_n)
        p_status = nutrient_suggestion(avg_p)
        k_status = nutrient_suggestion(avg_k)

        # 🌱 pH suggestion
        if avg_ph < 5.5:
            ph_suggestion = f"Soil is too acidic (pH {avg_ph}) 📉. Add lime."
            ph_flag = False
        elif avg_ph > 7.5:
            ph_suggestion = f"Soil is too alkaline (pH {avg_ph}) 🚀. Use sulfur or organic matter."
            ph_flag = False
        else:
            ph_suggestion = f"Soil pH is optimal (pH {avg_ph}).🌱"
            ph_flag = True

        # 💧 Moisture suggestion
        if avg_moisture < 20:
            moisture_suggestion = f"Moisture is low ({avg_moisture}%) 📉. Increase irrigation or use mulch."
            moisture_flag = False
        elif avg_moisture > 40:
            moisture_suggestion = f"Moisture is high ({avg_moisture}%) 🚀. Ensure proper drainage."
            moisture_flag = False
        else:
            moisture_suggestion = f"Moisture level is good ({avg_moisture}%).🌱 "
            moisture_flag = True

        # 🌾 Final soil health determination
        is_healthy = (
            n_status == "Optimal" and
            p_status == "Optimal" and
            k_status == "Optimal" and
            ph_flag and
            moisture_flag
        )

        soil_health = "Healthy ✅" if is_healthy else "Unhealthy ⚠️"

        # ✅ Final result
        analysis_result = [{
            "sample": 1,
            "Nitrogen Level": n_status,
            "Phosphorus Level": p_status,
            "Potassium Level": k_status,
            "pH Level": avg_ph,
            "Moisture Level": avg_moisture,
            "suggestion": f"{ph_suggestion} {moisture_suggestion}",
            "Soil Health": soil_health
        }]

        print("✅ ANALYSIS RESULT:", analysis_result)
        return analysis_result

    except Exception as e:
        print("❌ Error in analyze_soil_csv:", str(e))
        return [{
            "status": "error",
            "message": f"Error reading CSV: {str(e)}"
        }]



load_dotenv()

@api_view(['POST'])
def get_weather_report(request):
    location = request.data.get('location')

    if not location:
        return Response({'error': 'Location not provided'}, status=400)

    api_key = os.getenv('OPENWEATHER_API_KEY')
    base_url = "http://api.openweathermap.org/data/2.5/forecast"

    params = {
        "q": location,
        "appid": api_key,
        "units": "metric"
    }

    try:
        response = requests.get(base_url, params=params)
        data = response.json()

        if data.get("cod") != "200":
            return Response({'error': data.get("message", "API error")}, status=400)

        forecast = []

        for entry in data["list"]:
            forecast.append({
                "datetime": entry["dt_txt"],
                "temp": entry["main"]["temp"],
                "wind_speed": entry["wind"]["speed"],
                "weather": entry["weather"][0]["main"],
                "rain": entry.get("rain", {}).get("3h", 0)  # rainfall in last 3 hours
            })

        return Response({
            "location": data["city"]["name"],
            "forecast": forecast
        })

    except Exception as e:
        return Response({'error': str(e)}, status=500)
    
    

