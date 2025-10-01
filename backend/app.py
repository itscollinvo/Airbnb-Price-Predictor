"""
Improved Airbnb Price Prediction with Better Features
This should get R² > 0.7
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from math import radians, cos, sin, asin, sqrt
import warnings
import os
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class ImprovedAirbnbPrediction:
    def __init__(self, use_real_data=True):
        # Use Gradient Boosting - much better than Linear Regression
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.use_real_data = use_real_data
        self.real_data = None
        
        if use_real_data:
            self.load_real_data()
    
    def load_real_data(self):
        """Load and aggressively clean real Airbnb data"""
        try:
            if os.path.exists('listings.csv'):
                print("📂 Loading real Airbnb data...")
                df = pd.read_csv('listings.csv', low_memory=False)
                self.real_data = self.clean_airbnb_data(df)
                
                if self.real_data is not None and len(self.real_data) > 100:
                    print(f"✅ Loaded {len(self.real_data)} clean listings!")
                    print(f"   Price range: ${self.real_data['price'].min():.0f} - ${self.real_data['price'].max():.0f}")
                    print(f"   Median price: ${self.real_data['price'].median():.0f}")
                    return True
                else:
                    print("⚠️  Not enough valid data after cleaning")
                    self.use_real_data = False
            else:
                print("⚠️  listings.csv not found - using synthetic data")
                self.use_real_data = False
        except Exception as e:
            print(f"❌ Error: {e}")
            self.use_real_data = False
        return False
    
    def clean_airbnb_data(self, df):
        """Aggressive data cleaning for better model performance"""
        print("🧹 Cleaning data...")
        
        cleaned = pd.DataFrame()
        
        # 1. PRICE - Most critical
        if 'price' in df.columns:
            # Remove $, commas
            cleaned['price'] = df['price'].astype(str).str.replace('[\$,]', '', regex=True)
            cleaned['price'] = pd.to_numeric(cleaned['price'], errors='coerce')
            
            # Remove extreme outliers (keep middle 95%)
            q_low = cleaned['price'].quantile(0.025)
            q_high = cleaned['price'].quantile(0.975)
            cleaned = cleaned[(cleaned['price'] >= q_low) & (cleaned['price'] <= q_high)]
            
            # Remove unrealistic prices
            cleaned = cleaned[(cleaned['price'] >= 20) & (cleaned['price'] <= 1000)]
        else:
            print("❌ No price column!")
            return None
        
        # 2. BEDROOMS
        if 'bedrooms' in df.columns:
            cleaned['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
        elif 'beds' in df.columns:
            cleaned['bedrooms'] = pd.to_numeric(df['beds'], errors='coerce')
        else:
            cleaned['bedrooms'] = 1
        
        cleaned['bedrooms'] = cleaned['bedrooms'].fillna(1).clip(0, 10)
        
        # 3. BATHROOMS
        if 'bathrooms_text' in df.columns:
            # Extract number from "1.5 baths" or "2 shared baths"
            cleaned['bathrooms'] = df['bathrooms_text'].astype(str).str.extract('(\d+\.?\d*)')[0]
            cleaned['bathrooms'] = pd.to_numeric(cleaned['bathrooms'], errors='coerce')
        elif 'bathrooms' in df.columns:
            cleaned['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')
        else:
            cleaned['bathrooms'] = 1
        
        cleaned['bathrooms'] = cleaned['bathrooms'].fillna(1).clip(0, 8)
        
        # 4. PROPERTY TYPE
        if 'property_type' in df.columns:
            cleaned['property_type'] = df['property_type'].astype(str).str.lower()
        elif 'room_type' in df.columns:
            cleaned['property_type'] = df['room_type'].astype(str).str.lower()
        else:
            cleaned['property_type'] = 'apartment'
        
        # Simplify property types
        def simplify_property_type(pt):
            pt = str(pt).lower()
            if 'entire' in pt or 'house' in pt or 'home' in pt:
                return 'house'
            elif 'private' in pt or 'room' in pt:
                return 'private_room'
            elif 'shared' in pt:
                return 'shared_room'
            else:
                return 'apartment'
        
        cleaned['property_type'] = cleaned['property_type'].apply(simplify_property_type)
        
        # 5. AMENITIES - Count them
        if 'amenities' in df.columns:
            cleaned['amenity_count'] = df['amenities'].astype(str).str.count(',') + 1
            cleaned['amenity_count'] = cleaned['amenity_count'].clip(0, 50)
        else:
            cleaned['amenity_count'] = 5
        
        # 6. LOCATION
        if 'latitude' in df.columns:
            cleaned['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
        if 'longitude' in df.columns:
            cleaned['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
        
        # 7. ADDITIONAL USEFUL FEATURES
        
        # Number of reviews (popularity indicator)
        if 'number_of_reviews' in df.columns:
            cleaned['review_count'] = pd.to_numeric(df['number_of_reviews'], errors='coerce').fillna(0)
            cleaned['has_reviews'] = (cleaned['review_count'] > 0).astype(int)
        else:
            cleaned['review_count'] = 0
            cleaned['has_reviews'] = 0
        
        # Review score (quality indicator)
        if 'review_scores_rating' in df.columns:
            cleaned['review_score'] = pd.to_numeric(df['review_scores_rating'], errors='coerce')
            cleaned['review_score'] = cleaned['review_score'].fillna(cleaned['review_score'].median())
        else:
            cleaned['review_score'] = 90
        
        # Minimum nights (flexibility)
        if 'minimum_nights' in df.columns:
            cleaned['min_nights'] = pd.to_numeric(df['minimum_nights'], errors='coerce')
            cleaned['min_nights'] = cleaned['min_nights'].fillna(1).clip(1, 365)
        else:
            cleaned['min_nights'] = 1
        
        # Instant bookable
        if 'instant_bookable' in df.columns:
            cleaned['instant_bookable'] = (df['instant_bookable'] == 't').astype(int)
        else:
            cleaned['instant_bookable'] = 0
        
        # Host listings count (professional vs casual host)
        if 'calculated_host_listings_count' in df.columns:
            cleaned['host_listings'] = pd.to_numeric(df['calculated_host_listings_count'], errors='coerce')
            cleaned['host_listings'] = cleaned['host_listings'].fillna(1).clip(1, 100)
        else:
            cleaned['host_listings'] = 1
        
        # Accommodates (capacity)
        if 'accommodates' in df.columns:
            cleaned['accommodates'] = pd.to_numeric(df['accommodates'], errors='coerce')
            cleaned['accommodates'] = cleaned['accommodates'].fillna(2).clip(1, 16)
        else:
            cleaned['accommodates'] = cleaned['bedrooms'] * 2
        
        # Remove any rows with missing critical data
        cleaned = cleaned.dropna(subset=['price', 'bedrooms', 'bathrooms'])
        
        # Remove duplicates
        cleaned = cleaned.drop_duplicates()
        
        print(f"   Kept {len(cleaned)} listings after cleaning")
        
        return cleaned.reset_index(drop=True)
    
    def calculate_distance(self, lat1, lon1, lat2, lon2):
        """Haversine distance in miles"""
        lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
        c = 2 * asin(sqrt(a))
        return 3959 * c
    
    def geocode_address(self, address):
        """Simple geocoding"""
        locations = {
            'nyc': {'lat': 40.7128, 'lon': -74.0060, 'city': 'New York'},
            'manhattan': {'lat': 40.7831, 'lon': -73.9712, 'city': 'Manhattan'},
            'brooklyn': {'lat': 40.6782, 'lon': -73.9442, 'city': 'Brooklyn'},
            'queens': {'lat': 40.7282, 'lon': -73.7949, 'city': 'Queens'},
            'bronx': {'lat': 40.8448, 'lon': -73.8648, 'city': 'Bronx'},
            'la': {'lat': 34.0522, 'lon': -118.2437, 'city': 'Los Angeles'},
            'sf': {'lat': 37.7749, 'lon': -122.4194, 'city': 'San Francisco'},
            'chicago': {'lat': 41.8781, 'lon': -87.6298, 'city': 'Chicago'},
            'miami': {'lat': 25.7617, 'lon': -80.1918, 'city': 'Miami'},
            'boston': {'lat': 42.3601, 'lon': -71.0589, 'city': 'Boston'},
            'seattle': {'lat': 47.6062, 'lon': -122.3321, 'city': 'Seattle'},
        }
        
        addr_lower = address.lower()
        for key, coords in locations.items():
            if key in addr_lower:
                return coords
        return locations['nyc']
    
    def get_training_data(self, center_lat, center_lon, radius_miles=50):
        """Get training data with distance calculation"""
        if self.use_real_data and self.real_data is not None:
            df = self.real_data.copy()
            
            # Calculate distance from center
            if 'latitude' in df.columns and 'longitude' in df.columns:
                df['distance_miles'] = df.apply(
                    lambda row: self.calculate_distance(
                        center_lat, center_lon,
                        row['latitude'], row['longitude']
                    ), axis=1
                )
            else:
                df['distance_miles'] = np.random.uniform(0, radius_miles, len(df))
            
            # Filter by radius
            df = df[df['distance_miles'] <= radius_miles]
            
            return df
        else:
            # Fallback to synthetic data
            return self.generate_synthetic_data(center_lat, center_lon, 500)
    
    def generate_synthetic_data(self, center_lat, center_lon, n=500):
        """Generate realistic synthetic data"""
        np.random.seed(42)
        data = []
        
        for _ in range(n):
            bedrooms = np.random.choice([1, 1, 2, 2, 2, 3, 3, 4], p=[0.15, 0.15, 0.2, 0.2, 0.1, 0.1, 0.05, 0.05])
            bathrooms = np.random.choice([1, 1, 2, 2, 3], p=[0.4, 0.3, 0.2, 0.08, 0.02])
            prop_type = np.random.choice(['house', 'apartment', 'private_room'], p=[0.4, 0.4, 0.2])
            amenities = np.random.randint(5, 30)
            review_count = np.random.choice([0, 5, 20, 50, 100], p=[0.2, 0.3, 0.3, 0.15, 0.05])
            review_score = np.random.normal(90, 5)
            accommodates = bedrooms * 2
            
            lat_offset = (np.random.random() - 0.5) * 1.5
            lon_offset = (np.random.random() - 0.5) * 1.5
            distance = self.calculate_distance(center_lat, center_lon, 
                                              center_lat + lat_offset, 
                                              center_lon + lon_offset)
            
            # More realistic pricing
            base = 80
            base += bedrooms * 30
            base += bathrooms * 20
            base += amenities * 1.5
            base += (review_count / 10)
            base += (review_score - 90) * 2
            
            if prop_type == 'house':
                base *= 1.4
            elif prop_type == 'private_room':
                base *= 0.6
            
            base *= (1 - distance / 100)
            price = max(30, base + np.random.normal(0, 25))
            
            data.append({
                'price': round(price, 2),
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'property_type': prop_type,
                'amenity_count': amenities,
                'distance_miles': distance,
                'review_count': review_count,
                'review_score': review_score,
                'has_reviews': 1 if review_count > 0 else 0,
                'min_nights': np.random.choice([1, 2, 3, 7, 30]),
                'instant_bookable': np.random.choice([0, 1]),
                'host_listings': np.random.choice([1, 2, 5, 10]),
                'accommodates': accommodates,
                'latitude': center_lat + lat_offset,
                'longitude': center_lon + lon_offset
            })
        
        return pd.DataFrame(data)
    
    def prepare_features(self, df):
        """Create all features for model"""
        X = pd.DataFrame()
        
        # Basic features
        X['bedrooms'] = df['bedrooms']
        X['bathrooms'] = df['bathrooms']
        X['amenity_count'] = df['amenity_count']
        X['distance_miles'] = df['distance_miles']
        
        # Property type encoding
        property_types = ['house', 'apartment', 'private_room', 'shared_room']
        for pt in property_types:
            X[f'type_{pt}'] = (df['property_type'] == pt).astype(int)
        
        # Additional features
        X['review_count'] = df.get('review_count', 0)
        X['review_score'] = df.get('review_score', 90)
        X['has_reviews'] = df.get('has_reviews', 0)
        X['min_nights'] = df.get('min_nights', 1)
        X['instant_bookable'] = df.get('instant_bookable', 0)
        X['host_listings'] = df.get('host_listings', 1)
        X['accommodates'] = df.get('accommodates', df['bedrooms'] * 2)
        
        # Engineered features
        X['beds_per_bath'] = X['bedrooms'] / X['bathrooms']
        X['amenities_per_bedroom'] = X['amenity_count'] / (X['bedrooms'] + 1)
        X['price_indicator'] = X['bedrooms'] * X['bathrooms'] * X['amenity_count']
        X['is_close'] = (X['distance_miles'] < 5).astype(int)
        X['is_far'] = (X['distance_miles'] > 20).astype(int)
        
        return X
    
    def train_model(self, training_data):
        """Train improved model"""
        print(f"🎓 Training model on {len(training_data)} listings...")
        
        X = self.prepare_features(training_data)
        y = training_data['price']
        
        # Remove any infinite or NaN values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        self.feature_names = X.columns.tolist()
        
        # Evaluate
        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)
        
        train_r2 = r2_score(y_train, train_pred)
        test_r2 = r2_score(y_test, test_pred)
        train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
        
        print(f"   Training R²: {train_r2:.3f}")
        print(f"   Test R²: {test_r2:.3f}")
        print(f"   Test RMSE: ${test_rmse:.2f}")
        
        return {
            'train_r2': float(train_r2),
            'test_r2': float(test_r2),
            'train_rmse': float(train_rmse),
            'test_rmse': float(test_rmse),
            'using_real_data': self.use_real_data
        }
    
    def predict_price(self, bedrooms, bathrooms, property_type, amenity_count, distance_miles=0):
        """Make prediction"""
        if not self.is_trained:
            raise ValueError("Model not trained")
        
        # Create feature dictionary
        features = {
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'amenity_count': amenity_count,
            'distance_miles': distance_miles,
            'type_house': 1 if property_type == 'house' else 0,
            'type_apartment': 1 if property_type == 'apartment' else 0,
            'type_private_room': 1 if property_type == 'private_room' else 0,
            'type_shared_room': 1 if property_type == 'shared_room' else 0,
            'review_count': 10,
            'review_score': 90,
            'has_reviews': 1,
            'min_nights': 2,
            'instant_bookable': 1,
            'host_listings': 1,
            'accommodates': bedrooms * 2,
            'beds_per_bath': bedrooms / bathrooms,
            'amenities_per_bedroom': amenity_count / (bedrooms + 1),
            'price_indicator': bedrooms * bathrooms * amenity_count,
            'is_close': 1 if distance_miles < 5 else 0,
            'is_far': 1 if distance_miles > 20 else 0
        }
        
        # Create DataFrame with correct column order
        X = pd.DataFrame([features])[self.feature_names]
        X_scaled = self.scaler.transform(X)
        
        price = self.model.predict(X_scaled)[0]
        return max(20, round(price, 2))


# Initialize predictor
predictor = ImprovedAirbnbPrediction(use_real_data=True)

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'using_real_data': predictor.use_real_data,
        'data_size': len(predictor.real_data) if predictor.real_data is not None else 0
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        address = data.get('address', 'NYC')
        bedrooms = int(data.get('bedrooms', 2))
        bathrooms = int(data.get('bathrooms', 1))
        property_type = data.get('propertyType', 'apartment').lower()
        amenities = data.get('amenities', {})
        amenity_count = sum(1 for v in amenities.values() if v)
        
        location = predictor.geocode_address(address)
        training_data = predictor.get_training_data(location['lat'], location['lon'], 50)
        
        if len(training_data) < 50:
            return jsonify({
                'success': False,
                'error': f'Only {len(training_data)} listings found. Need at least 50.'
            }), 400
        
        metrics = predictor.train_model(training_data)
        predicted_price = predictor.predict_price(bedrooms, bathrooms, property_type, amenity_count, 0)
        
        nearby = training_data.nlargest(10, 'price')[[
            'bedrooms', 'bathrooms', 'property_type', 'amenity_count', 'distance_miles', 'price'
        ]].rename(columns={'price': 'price_per_night'}).to_dict('records')
        
        return jsonify({
            'success': True,
            'prediction': {
                'price': predicted_price,
                'location': location['city'],
                'coordinates': {'lat': location['lat'], 'lon': location['lon']}
            },
            'metrics': {
                'r2': round(metrics['test_r2'], 3),
                'rmse': round(metrics['test_rmse'], 2),
                'train_samples': len(training_data),
                'using_real_data': metrics['using_real_data']
            },
            'nearbyListings': nearby
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    print("="*60)
    print("🚀 IMPROVED Airbnb Price Prediction API")
    print("="*60)
    if predictor.use_real_data:
        print(f"✅ Using REAL data ({len(predictor.real_data)} listings)")
    else:
        print("⚠️  Using SYNTHETIC data")
    print("\nExpected R² Score: > 0.7")
    print("Server: http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, port=5000)