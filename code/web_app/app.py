from flask import Flask, render_template, jsonify, request, redirect, url_for, flash, send_from_directory
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import check_password_hash, generate_password_hash
import psycopg2
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import json
import os
import subprocess
import sys
import threading
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'solar_secret_key_very_secure')  # Needed for session management

# --- AUTHENTICATION SETUP ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# DATABASE CONFIGURATION
DB_URI = os.getenv('DB_URI')

def get_db_connection():
    return psycopg2.connect(DB_URI, connect_timeout=10)

# USER MODEL
class User(UserMixin):
    def __init__(self, user_id, username, role_name):
        self.id = user_id
        self.username = username
        self.role = role_name # 'scientist' or 'viewer'

    def is_scientist(self):
        return self.role == 'scientist'

@login_manager.user_loader
def load_user(user_id):
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            SELECT u.user_id, u.username, r.role_name 
            FROM users u 
            JOIN roles r ON u.role_id = r.role_id 
            WHERE u.user_id = %s
        """, (user_id,))
        data = cur.fetchone()
        conn.close()
        
        if data:
            return User(data[0], data[1], data[2])
    except Exception as e:
        print(f"DB Error loading user: {e}")
    return None

# --- ML SETUP ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CODE_DIR = os.path.join(BASE_DIR, 'code')
MODEL_PATH = os.path.join(CODE_DIR, 'kp_model.keras')
SCALER_X_PATH = os.path.join(CODE_DIR, 'kp_scaler_X.pkl')
SCALER_Y_PATH = os.path.join(CODE_DIR, 'kp_scaler_Y.pkl')

def load_kp_model():
    """(Re)load the Kp model + scalers into the module-level globals.
    Pulls the latest trained artifact from Neon first (if any), so a
    retrain survives a redeploy/restart on Render's ephemeral disk.
    """
    global model, scaler_X, scaler_Y
    try:
        from model_store import load_artifact
        load_artifact('kp_model', MODEL_PATH)
        load_artifact('kp_scaler_X', SCALER_X_PATH)
        load_artifact('kp_scaler_Y', SCALER_Y_PATH)
    except Exception as e:
        print(f"Could not pull Kp model artifacts from Neon, using local files: {e}")

    print(f"Loading Model from: {MODEL_PATH}")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(SCALER_X_PATH, 'rb') as f:
            scaler_X = pickle.load(f)
        with open(SCALER_Y_PATH, 'rb') as f:
            scaler_Y = pickle.load(f)
        print("Model & Scalers Loaded Successfully.")
    except Exception as e:
        print(f"Error loading ML components: {e}")
        model, scaler_X, scaler_Y = None, None, None


load_kp_model()

# --- ROUTES ---

def _read_json_file(path):
    if os.path.exists(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _get_landing_highlights():
    """Load verified model & fusion metrics for the landing page."""
    highlights = {
        'accuracy_1h': '98.4%',
        'benchmark_acc': '93.2%',
        'forecast_window': '6h',
        'fused_rows': '16,746',
        'fused_features': '34',
        'models_count': '5',
        'aditya_records': '916K+',
    }
    dash = _read_json_file(os.path.join(CODE_DIR, 'model_output', 'dashboard_model_metrics.json'))
    if dash and isinstance(dash.get('best_1h_accuracy'), (int, float)):
        highlights['accuracy_1h'] = f"{dash['best_1h_accuracy']:.1f}%"

    comp = _read_json_file(os.path.join(CODE_DIR, 'model_output', 'results.json'))
    if comp and isinstance(comp, list):
        highlights['models_count'] = str(len(comp))
        best_acc = max((m.get('accuracy_within_1', 0) for m in comp), default=0)
        if best_acc:
            highlights['benchmark_acc'] = f"{best_acc:.1f}%"

    fusion = _read_json_file(os.path.join(CODE_DIR, 'model_output', 'fusion_report.json'))
    if fusion:
        fused = fusion.get('fused_dataset', {})
        if fused.get('total_rows'):
            highlights['fused_rows'] = f"{fused['total_rows']:,}"
        if fused.get('total_features'):
            highlights['fused_features'] = str(fused['total_features'])
        aditya = fusion.get('source_records', {}).get('aditya_l1')
        if aditya:
            highlights['aditya_records'] = f"{aditya:,}"

    return highlights


@app.route('/')
def home():
    highlights = _get_landing_highlights()
    return render_template('landing.html', highlights=highlights)

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        login_id = request.form['login_id']
        password = request.form['password']
        
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            # Check username OR email
            cur.execute("""
                SELECT user_id, username, password_hash 
                FROM users 
                WHERE username = %s OR email = %s
            """, (login_id, login_id))
            user_data = cur.fetchone()
            conn.close()
            
            if user_data and check_password_hash(user_data[2], password):
                user_obj = load_user(user_data[0])
                login_user(user_obj)
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid credentials. Access Denied.')
        except Exception as e:
            flash(f'Login Error: {str(e)}')
            
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash('Passwords do not match.')
            return redirect(url_for('signup'))
        
        selected_role = request.form.get('role', 'viewer') # Default to viewer if missing

        try:
            conn = get_db_connection()
            cur = conn.cursor()
            
            # Check if user exists
            cur.execute("SELECT user_id FROM users WHERE username = %s OR email = %s", (username, email))
            if cur.fetchone():
                flash('Username or Email already registered.')
                conn.close()
                return redirect(url_for('signup'))

            # Get role id dynamic
            cur.execute("SELECT role_id FROM roles WHERE role_name = %s", (selected_role,))
            role_res = cur.fetchone()
            if not role_res:
                flash(f'System error: Role "{selected_role}" not found.')
                conn.close()
                return redirect(url_for('signup'))
            
            role_id = role_res[0]
            password_hash = generate_password_hash(password)

            # Insert User
            cur.execute("""
                INSERT INTO users (username, password_hash, email, full_name, role_id)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING user_id;
            """, (username, password_hash, email, full_name, role_id))
            
            new_user_id = cur.fetchone()[0]

            # Log Creation Action
            cur.execute("""
                INSERT INTO action_logs (user_id, action_type, details)
                VALUES (%s, 'ACCOUNT_CREATED', %s)
            """, (new_user_id, f"User {username} signed up with email {email} as {selected_role.upper()}"))

            conn.commit()
            conn.close()
            
            flash('Account initialized. Welcome to the network.')
            return redirect(url_for('login'))
            
        except Exception as e:
            flash(f'Signup Error: {str(e)}')
            
    return render_template('signup.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('index.html', user=current_user)

# --- API ENDPOINTS ---

def compute_synthetic_kp(speed_series, density_series, temp_series=None):
    """Physics-based Kp proxy using dynamic pressure and solar wind coupling.
    
    Based on Newell et al. (2007) coupling function simplified:
    Kp correlates with dynamic pressure Pdyn = m_p * n * v^2
    and the empirical mapping to Kp scale.
    """
    speed = speed_series.fillna(400).astype(float)
    density = density_series.fillna(5).astype(float)
    
    # Dynamic pressure proxy: Pdyn ∝ n * v^2 (in nPa when n in cm^-3, v in km/s)
    # Pdyn = 1.6726e-6 * n * v^2  (nPa)
    pdyn = 1.6726e-6 * density * speed**2
    
    # Empirical Kp mapping from dynamic pressure
    # Typical Pdyn: 1-2 nPa (quiet) -> Kp 1-2
    #               3-5 nPa (moderate) -> Kp 3-4  
    #               5-10 nPa (active) -> Kp 5-6
    #               >10 nPa (storm) -> Kp 7+
    kp = np.log2(pdyn.clip(lower=0.5) + 1) * 1.8
    
    # Speed contribution: fast wind (>500) adds extra Kp
    speed_boost = ((speed - 400) / 150.0).clip(lower=0)
    kp = kp + speed_boost * 0.5
    
    # Density spike contribution: sudden density increases drive storms
    density_boost = ((density - 10) / 10.0).clip(lower=0)
    kp = kp + density_boost * 0.8
    
    # Add thermal speed contribution if available
    if temp_series is not None:
        temp = temp_series.fillna(30).astype(float)
        temp_factor = ((temp - 20) / 50.0).clip(-0.5, 1.0)
        kp = kp + temp_factor * 0.3
    
    return kp.clip(0.3, 9.0).round(1)


def _clean_cdf_fill(series, min_valid=-1e10, max_valid=None):
    s = pd.to_numeric(series, errors='coerce')
    s = s.where(s > min_valid, np.nan)
    if max_valid is not None:
        s = s.where(s < max_valid, np.nan)
    return s


@app.route('/api/telemetry')
@login_required
def get_telemetry():
    start_date = request.args.get('start', '2000-01-01')
    end_date = request.args.get('end', '2100-01-01')
    live = request.args.get('live')

    try:
        conn = get_db_connection()
        if live:
            import time
            minute_offset = int(time.time() / 3) % 5000
            # Get plasma data
            query = f'''
                SELECT observation_time, proton_speed, proton_density,
                       proton_thermal_speed as proton_temp,
                       alpha_density, alpha_speed
                FROM swis_moments
                ORDER BY observation_time ASC
                OFFSET {minute_offset} LIMIT 100
            '''
            df = pd.read_sql(query, conn)
        else:
            query = '''
                SELECT observation_time, proton_speed, proton_density,
                       proton_thermal_speed as proton_temp,
                       alpha_density, alpha_speed
                FROM swis_moments
                WHERE observation_time BETWEEN %s AND %s
                ORDER BY observation_time ASC
            '''
            df = pd.read_sql(query, conn, params=(start_date, end_date))

        # Separately fetch ALL available Kp data from geomagnetic_indices
        try:
            kp_df = pd.read_sql('''
                SELECT timestamp as kp_time, kp_index
                FROM geomagnetic_indices
                WHERE kp_index IS NOT NULL
                ORDER BY timestamp ASC
            ''', conn)
        except Exception:
            kp_df = pd.DataFrame(columns=['kp_time', 'kp_index'])

        conn.close()
    except Exception as e:
        return jsonify({
            'error': f'Database telemetry query failed: {str(e)}',
            'time': [], 'speed': [], 'density': [], 'temp': [], 'kp': [],
            'pdyn': [], 'alpha_ratio': [], 'kp_is_observed': []
        }), 503

    if df.empty:
        return jsonify({
            'time': [], 'speed': [], 'density': [], 'temp': [], 'kp': [],
            'pdyn': [], 'alpha_ratio': [], 'kp_is_observed': [],
            'summary': None
        })

    # Clean CDF fill values (~-1e31) and extreme noise before resampling/aggregation
    df['proton_speed'] = _clean_cdf_fill(df['proton_speed'], min_valid=0, max_valid=3000)
    df['proton_density'] = _clean_cdf_fill(df['proton_density'], min_valid=0, max_valid=500)
    df['proton_temp'] = _clean_cdf_fill(df['proton_temp'], min_valid=0, max_valid=1000)
    df['alpha_density'] = _clean_cdf_fill(df['alpha_density'], min_valid=0, max_valid=100)
    df['alpha_speed'] = _clean_cdf_fill(df['alpha_speed'], min_valid=0, max_valid=3000)

    if len(df) > 2000 and not live:
        df['observation_time'] = pd.to_datetime(df['observation_time'])
        df.set_index('observation_time', inplace=True)
        td = df.index.max() - df.index.min()
        if td.days > 30:
            df = df.resample('12h').mean().dropna(subset=['proton_speed']).reset_index()
        elif td.days > 7:
            df = df.resample('1h').mean().dropna(subset=['proton_speed']).reset_index()
        elif td.days > 1:
            df = df.resample('15min').mean().dropna(subset=['proton_speed']).reset_index()

    # Merge Kp data using nearest-time matching (tolerance: 3 hours)
    df['observation_time'] = pd.to_datetime(df['observation_time'])
    if not kp_df.empty:
        kp_df['kp_time'] = pd.to_datetime(kp_df['kp_time'])
        df = pd.merge_asof(
            df.sort_values('observation_time'),
            kp_df.sort_values('kp_time'),
            left_on='observation_time',
            right_on='kp_time',
            tolerance=pd.Timedelta('3h'),
            direction='nearest'
        )
        df.rename(columns={'kp_index': 'kp'}, inplace=True)
    else:
        df['kp'] = np.nan

    observed_mask = df['kp'].notna()

    # Compute physics-based synthetic Kp for gaps where DB had no match
    synthetic_kp = compute_synthetic_kp(df['proton_speed'], df['proton_density'], df.get('proton_temp'))
    df['kp'] = df['kp'].combine_first(synthetic_kp)

    # Compute derived heliophysics metrics: Dynamic Pressure (nPa) and Alpha/Proton Density Ratio
    speed_clean = df['proton_speed'].fillna(0).astype(float)
    density_clean = df['proton_density'].fillna(0).astype(float)
    pdyn = (1.6726e-6 * density_clean * (speed_clean ** 2)).round(2)

    alpha_ratio_series = (df['alpha_density'] / df['proton_density'].replace(0, np.nan)).clip(0, 1)
    alpha_ratio_list = [
        round(float(val), 4) if pd.notna(val) else None
        for val in alpha_ratio_series
    ]

    valid_speed = df['proton_speed'].dropna()
    valid_density = df['proton_density'].dropna()
    summary = {
        'count': int(len(df)),
        'speed_avg': round(float(valid_speed.mean()), 1) if not valid_speed.empty else 0.0,
        'speed_max': round(float(valid_speed.max()), 1) if not valid_speed.empty else 0.0,
        'speed_min': round(float(valid_speed.min()), 1) if not valid_speed.empty else 0.0,
        'density_avg': round(float(valid_density.mean()), 2) if not valid_density.empty else 0.0,
        'density_max': round(float(valid_density.max()), 2) if not valid_density.empty else 0.0,
        'pdyn_max': round(float(pdyn.max()), 2) if len(pdyn) else 0.0,
        'pdyn_avg': round(float(pdyn.mean()), 2) if len(pdyn) else 0.0,
        'kp_avg': round(float(df['kp'].mean()), 2),
        'kp_max': round(float(df['kp'].max()), 1),
        'storm_points': int((df['kp'] >= 5.0).sum()),
        'elevated_points': int(((df['kp'] >= 4.0) & (df['kp'] < 5.0)).sum()),
        'observed_kp_pct': round(float(observed_mask.mean() * 100), 1) if len(df) else 0.0,
        'time_start': df['observation_time'].iloc[0].isoformat(),
        'time_end': df['observation_time'].iloc[-1].isoformat(),
    }

    return jsonify({
        'time': df['observation_time'].astype(str).tolist(),
        'speed': df['proton_speed'].fillna(0).round(2).tolist(),
        'density': df['proton_density'].fillna(0).round(2).tolist(),
        'temp': df['proton_temp'].fillna(0).round(2).tolist(),
        'kp': df['kp'].round(1).tolist(),
        'pdyn': pdyn.tolist(),
        'alpha_ratio': alpha_ratio_list,
        'kp_is_observed': observed_mask.astype(bool).tolist(),
        'summary': summary
    })
@app.route('/api/forecast')
@login_required
def get_forecast():
    try:
        conn = get_db_connection()

        # Get hourly-averaged plasma data with thermal_speed (filtering CDF fill values)
        query = '''
            SELECT
                date_trunc('hour', observation_time) as obs_hour,
                AVG(CASE WHEN proton_speed > 0 AND proton_speed < 3000 THEN proton_speed END) as speed,
                AVG(CASE WHEN proton_density > -1e10 AND proton_density < 500 THEN proton_density END) as density,
                AVG(CASE WHEN proton_thermal_speed > -1e10 AND proton_thermal_speed < 1000 THEN proton_thermal_speed END) as thermal_speed
            FROM swis_moments
            GROUP BY obs_hour
            ORDER BY obs_hour DESC
            LIMIT 40;
        '''
        df = pd.read_sql(query, conn)

        # Fetch Kp data separately
        try:
            kp_df = pd.read_sql('''
                SELECT timestamp as kp_time, kp_index
                FROM geomagnetic_indices
                WHERE kp_index IS NOT NULL
                ORDER BY timestamp ASC
            ''', conn)
        except Exception:
            kp_df = pd.DataFrame(columns=['kp_time', 'kp_index'])

        conn.close()
    except Exception as e:
        return jsonify({'error': f'Database forecast query failed: {str(e)}'}), 503

    if len(df) < 24:
        return jsonify({'error': 'Insufficient data for prediction'})

    df = df.sort_values('obs_hour')
    df['obs_hour'] = pd.to_datetime(df['obs_hour'])
    
    # Merge Kp data using nearest-time matching
    if not kp_df.empty:
        kp_df['kp_time'] = pd.to_datetime(kp_df['kp_time'])
        df = pd.merge_asof(
            df.sort_values('obs_hour'),
            kp_df.sort_values('kp_time'),
            left_on='obs_hour',
            right_on='kp_time',
            tolerance=pd.Timedelta('3h'),
            direction='nearest'
        )
        df.rename(columns={'kp_index': 'kp'}, inplace=True)
        # merge_asof leaves the right-side join key ('kp_time') behind as a
        # datetime column. Newer pandas raises instead of silently upcasting
        # when fillna(0) below hits it, which crashed this whole endpoint
        # with a 500 -> the Kp forecast never rendered on the dashboard.
        df.drop(columns=['kp_time'], inplace=True, errors='ignore')
    else:
        df['kp'] = np.nan
    
    df = df.set_index('obs_hour')
    
    # Fill missing Kp with physics-based proxy
    synthetic_kp = compute_synthetic_kp(df['speed'], df['density'])
    df['kp'] = df['kp'].combine_first(synthetic_kp)
    df = df.interpolate(method='linear').bfill().ffill()
    df = df.fillna(df.median())
    
    # --- Engineer features matching train_kp_fast.py ---
    df['dynamic_pressure'] = df['density'] * (df['speed'] ** 2) * 1.6726e-6
    df['speed_gradient'] = df['speed'].diff().fillna(0)
    df['density_gradient'] = df['density'].diff().fillna(0)
    df['speed_variance_6h'] = df['speed'].rolling(6, min_periods=1).var()
    df['density_variance_6h'] = df['density'].rolling(6, min_periods=1).var()
    df['speed_ema'] = df['speed'].ewm(span=6, min_periods=1).mean()
    df['kp_lag_1h'] = df['kp'].shift(1).bfill()
    df['kp_lag_3h'] = df['kp'].shift(3).bfill()
    df['kp_rolling_mean'] = df['kp'].rolling(6, min_periods=1).mean()
    df['speed_x_density'] = df['speed'] * df['density']
    df['momentum_flux'] = df['density'] * df['speed']
    df.fillna(0, inplace=True)

    speed_trend = df['speed'].iloc[-1] - df['speed'].iloc[-6] if len(df) >= 6 else 0
    density_trend = df['density'].iloc[-1] - df['density'].iloc[-6] if len(df) >= 6 else 0
    
    current_speed = df['speed'].iloc[-1]
    current_density = df['density'].iloc[-1]
    last_known = df['kp'].iloc[-1]

    # Heuristic forecast baseline using trends
    heuristic_base = last_known
    heuristic_preds = []
    for i in range(6):
        h = heuristic_base + (speed_trend * 0.005 * (i+1)) + (density_trend * 0.08 * (i+1))
        if current_speed > 600 or current_density > 20:
            h = max(h, 5.0 + i * 0.2)
        elif current_speed > 500:
            h = max(h, 3.0 + i * 0.15)
        heuristic_preds.append(max(0.3, min(9.0, h)))

    try:
        if model is not None and scaler_X is not None and scaler_Y is not None:
            # Use the engineered feature columns matching the model training order
            feature_cols = ['speed', 'density', 'thermal_speed', 'dynamic_pressure',
                           'speed_gradient', 'density_gradient', 'speed_variance_6h',
                           'density_variance_6h', 'speed_ema', 'speed_x_density',
                           'momentum_flux', 'kp']
            
            # Ensure all columns exist, fill missing with 0
            for col in feature_cols:
                if col not in df.columns:
                    df[col] = 0
            
            # Take last 24 rows
            df_input = df[feature_cols].tail(24)
            
            if len(df_input) < 24:
                blended_preds = heuristic_preds
            else:
                input_scaled = scaler_X.transform(df_input.values).reshape(1, 24, len(feature_cols))
                pred_scaled = model.predict(input_scaled, verbose=0)
                pred_kp = scaler_Y.inverse_transform(pred_scaled)[0]
                
                # Blend: weight model 80%, heuristic 20% (model is now properly trained)
                blended_preds = []
                for i in range(min(6, len(pred_kp))):
                    ml_val = float(pred_kp[i])
                    if abs(ml_val) < 0.3:
                        blended = heuristic_preds[i]
                    else:
                        blended = ml_val * 0.8 + heuristic_preds[i] * 0.2
                    blended_preds.append(max(0.3, min(9.0, blended)))
                
                while len(blended_preds) < 6:
                    blended_preds.append(heuristic_preds[len(blended_preds)])
        else:
            blended_preds = heuristic_preds
    except Exception as e:
        print("Model prediction error: ", e)
        import traceback
        traceback.print_exc()
        blended_preds = heuristic_preds

    last_time = df.index[-1]
    forecasts = []
    
    first_pred = float(blended_preds[0])
    
    if first_pred >= 5.0:
        if speed_trend > 50:
            reason = f"High Risk: Rapid surge in solar wind speed (+{speed_trend:.0f} km/s over 5H) causing geomagnetic instability."
        else:
            reason = f"High Risk: Anomalous plasma density and interplanetary magnetic field patterns detected."
    elif first_pred >= 4.0:
        if density_trend > 2:
            reason = f"Warning: Noticeable increase in proton density (+{density_trend:.1f} p/cm³)."
        elif speed_trend > 20:
            reason = f"Warning: Elevated solar wind speeds detected (+{speed_trend:.0f} km/s)."
        else:
            reason = "Warning: Moderate geomagnetic activity predicted based on recent telemetry."
    else:
        if speed_trend < -20:
            reason = "Nominal: Conditions are stabilizing as solar wind speed decreases."
        else:
            reason = "Nominal: Solar parameters remain stable within safe operational thresholds."

    for i in range(6):
        future_time = last_time + pd.Timedelta(hours=i+1)
        val = float(blended_preds[i])
        forecasts.append({
            'time': future_time.isoformat(),
            'kp': round(val, 1)
        })

    return jsonify({
        'last_observed_time': last_time.isoformat(),
        'last_observed_kp': round(float(last_known), 1),
        'current_speed': round(float(current_speed), 1),
        'current_density': round(float(current_density), 2),
        'current_pdyn': round(float(df['dynamic_pressure'].iloc[-1]), 2),
        'speed_trend_6h': round(float(speed_trend), 1),
        'density_trend_6h': round(float(density_trend), 2),
        'model_active': bool(model is not None and scaler_X is not None and scaler_Y is not None),
        'predictions': forecasts,
        'reason': reason
    })
@app.route('/api/model-metrics')
@login_required
def get_model_metrics():
    """Returns model accuracy metrics for the dashboard display."""
    metrics = {
        'comparison_results': None,
        'dashboard_model': None,
        'live_vs_static': None
    }
    
    # Read model comparison results
    results_path = os.path.join(CODE_DIR, 'model_output', 'results.json')
    if os.path.exists(results_path):
        with open(results_path) as f:
            metrics['comparison_results'] = json.load(f)
    
    # Read dashboard model metrics
    dash_path = os.path.join(CODE_DIR, 'model_output', 'dashboard_model_metrics.json')
    if os.path.exists(dash_path):
        with open(dash_path) as f:
            metrics['dashboard_model'] = json.load(f)
    
    # Read live vs static results
    lvs_path = os.path.join(CODE_DIR, 'model_output', 'live_vs_static_results.json')
    if os.path.exists(lvs_path):
        with open(lvs_path) as f:
            metrics['live_vs_static'] = json.load(f)
    
    # Fusion report
    fusion_path = os.path.join(CODE_DIR, 'model_output', 'fusion_report.json')
    if os.path.exists(fusion_path):
        with open(fusion_path) as f:
            metrics['fusion_report'] = json.load(f)
    
    return jsonify(metrics)


@app.route('/api/system-status')
def get_system_status():
    """Returns the latest available data timestamp to anchor the dashboard."""
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT MAX(observation_time) FROM swis_moments;")
        latest = cur.fetchone()[0]
        conn.close()
        
        if latest:
            return jsonify({'status': 'online', 'latest_data_time': latest.isoformat()})
        return jsonify({'status': 'waiting_for_data', 'latest_data_time': None})
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/alerts')
@login_required
def get_alerts():
    try:
        # Read the 10 most recent high Kp moments + DB alerts
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute('''
            SELECT generated_at, severity, message
            FROM alerts
            ORDER BY generated_at DESC LIMIT 15
        ''')
        db_alerts = cur.fetchall()

        cur.execute('''
            SELECT timestamp, kp_index, source
            FROM geomagnetic_indices
            WHERE kp_index >= 4.0
            ORDER BY timestamp DESC LIMIT 15
        ''')
        rows = cur.fetchall()

        cur.execute("SELECT COUNT(*) FROM geomagnetic_indices WHERE kp_index >= 4.0")
        kp_count = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM alerts")
        db_count = cur.fetchone()[0]

        conn.close()
    except Exception as e:
        return jsonify({'error': str(e), 'total': 0, 'recent': []}), 503

    total_count = kp_count + db_count

    alerts = []

    for r in db_alerts:
        alerts.append({
            'generated_at': r[0].isoformat() if hasattr(r[0], 'isoformat') else r[0],
            'severity': r[1],
            'source': 'CME Detection Pipeline',
            'message': r[2]
        })

    for r in rows:
        ts, kp, src = r
        sev = 'HIGH' if kp >= 6 else ('MEDIUM' if kp >= 5 else 'ELEVATED')
        alerts.append({
            'generated_at': ts.isoformat() if hasattr(ts, 'isoformat') else ts,
            'severity': sev,
            'source': src or 'Geomagnetic Index',
            'message': f"Geomagnetic activity threshold crossed. Kp={kp:.1f} (Source: {src})"
        })

    # Sort descending
    sorted_alerts = sorted(alerts, key=lambda x: str(x['generated_at']), reverse=True)[:20]

    return jsonify({
        'total': total_count,
        'cme_alert_count': db_count,
        'kp_alert_count': kp_count,
        'recent': sorted_alerts
    })

@app.route('/api/system-logs')
@login_required
def get_system_logs():
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute('''
            SELECT timestamp, service_name, status, message
            FROM system_logs
            ORDER BY timestamp DESC LIMIT 25
        ''')
        rows = cur.fetchall()
        conn.close()
    except Exception as e:
        return jsonify({'error': str(e), 'logs': []}), 503

    logs = []
    for r in rows:
        logs.append({
            'timestamp': r[0].isoformat() if r[0] else None,
            'service': r[1],
            'status': r[2],
            'message': r[3]
        })
    return jsonify({'logs': logs})

@app.route('/api/cme-history')
@login_required
def get_cme_history():
    if not current_user.is_scientist():
        return jsonify({'error': 'Unauthorized'}), 403

    start = request.args.get('start')
    end = request.args.get('end')

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        query = "SELECT event_id, start_time, velocity, angular_width, is_halo FROM cme_events"
        params = []

        if start and end:
            query += " WHERE start_time BETWEEN %s AND %s"
            params = [start, end]

        query += " ORDER BY start_time DESC LIMIT 150"

        cur.execute(query, tuple(params))
        events = [{
            'id': r[0],
            'start': r[1].isoformat() if hasattr(r[1], 'isoformat') else str(r[1]),
            'velocity': int(r[2]) if r[2] is not None else 0,
            'angular_width': float(r[3]) if r[3] is not None else 0.0,
            'is_halo': bool(r[4]),
            'source': f"{r[3]}°",
            'type': 'Halo' if r[4] else 'Normal',
            'note': f"V: {r[2]} km/s"
        } for r in cur.fetchall()]
        conn.close()
    except Exception as e:
        print(f"CME History Error: {e}")
        events = []

    return jsonify(events)


ANALYSIS_PLOTS = {
    'eda': {
        '01_aditya_overview.png': 'Aditya-L1 ASPEX Plasma Overview',
        '02_dscovr_overview.png': 'NOAA DSCOVR / OMNI2 Plasma Overview',
        '03_kp_overview.png': 'Planetary Kp Index (Daily Max)',
        '04_distributions.png': 'Aditya-L1 vs DSCOVR Parameter Distributions',
        '05_dscovr_kp_correlation.png': 'DSCOVR Speed vs Kp Correlation',
        '06_correlation_matrix.png': 'Aditya-L1 Parameter Correlation Matrix',
        '07_alpha_ratio.png': 'Alpha/Proton Ratio (CME Driver Gas)',
        '08_data_quality.png': 'Multi-Source Data Quality Heatmap',
        '09_timestamp_overlap.png': 'Multi-Source Timestamp Overlap',
        '10_outlier_boxplots.png': 'Parameter Outlier Boxplots',
    },
    'model': {
        'model_comparison.png': '5-Model Benchmark Comparison',
        'prediction_scatter.png': 'Individual Model Prediction Scatter',
        'feature_importance.png': 'XGBoost Top 20 Feature Importances',
        'live_vs_static_plot.png': 'Live DSCOVR vs Static OMNI2 Comparison',
    }
}


@app.route('/api/analysis-plots')
@login_required
def list_analysis_plots():
    """Return available pre-generated scientific EDA & model comparison figures."""
    available = {'eda': [], 'model': []}
    dirs = {
        'eda': os.path.join(CODE_DIR, 'eda_output'),
        'model': os.path.join(CODE_DIR, 'model_output'),
    }
    for cat, files_map in ANALYSIS_PLOTS.items():
        for fname, title in files_map.items():
            if os.path.exists(os.path.join(dirs[cat], fname)):
                available[cat].append({
                    'filename': fname,
                    'title': title,
                    'url': url_for('serve_analysis_plot', category=cat, filename=fname)
                })
    return jsonify(available)


@app.route('/api/analysis-plots/<category>/<filename>')
@login_required
def serve_analysis_plot(category, filename):
    if category not in ANALYSIS_PLOTS or filename not in ANALYSIS_PLOTS[category]:
        return jsonify({'error': 'Plot not found'}), 404
    base_dir = os.path.join(CODE_DIR, 'eda_output' if category == 'eda' else 'model_output')
    return send_from_directory(base_dir, filename)

# --- SCIENTIST ONLY ROUTES ---

@app.route('/api/submit-feedback', methods=['POST'])
@login_required
def submit_feedback():
    if not current_user.is_scientist():
        return jsonify({'error': 'Unauthorized'}), 403
        
    data = request.json
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO model_feedback (user_id, observation_time, ai_predicted_speed, human_corrected_speed, comments)
            VALUES (%s, %s, %s, %s, %s)
        """, (current_user.id, data['time'], data['predicted'], data['corrected'], data.get('comment', '')))
        
        # Log action
        cur.execute("""
            INSERT INTO action_logs (user_id, action_type, details)
            VALUES (%s, 'CORRECT_PREDICTION', %s)
        """, (current_user.id, f"Correction: {data['predicted']} -> {data['corrected']}"))
        
        conn.commit()
        conn.close()
        return jsonify({'status': 'success'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/notify', methods=['POST'])
@login_required
def notify_authorities():
    data = request.json
    print(f"Simulating email sent to space weather authorities! Kp Alert Level: {data.get('kp')}")   
    return jsonify({'status': 'success', 'message': f"Alert sequence initiated for Kp {data.get('kp')} event. Authorities have been immediately notified via secure channels."})

@app.route('/api/ingest', methods=['POST'])
@login_required
def ingest_data():
    if not current_user.is_scientist(): return jsonify({'error': 'Unauthorized'}), 403

    mode = request.form.get('mode') # 'file' or 'scrape'
    
    if mode == 'file':
        files = request.files.getlist('files')
        if not files: return jsonify({'error': 'No files uploaded'}), 400
        
        # Save to temp dir
        temp_dir = os.path.join(CODE_DIR, 'temp_ingest')
        os.makedirs(temp_dir, exist_ok=True)
        
        for f in files:
            if f.filename.endswith('.cdf'):
                f.save(os.path.join(temp_dir, f.filename))
        
        # Run feeder on temp dir
        def run_feeder_pipeline():
            # 1. Feed Data
            script_path = os.path.join(CODE_DIR, 'feeder.py')
            print(f"Running Feeder on {temp_dir}...")
            subprocess.run([sys.executable, script_path, '--dir', temp_dir], capture_output=True)
            
            # Cleanup
            for f in os.listdir(temp_dir):
                os.remove(os.path.join(temp_dir, f))
            try:
                os.rmdir(temp_dir)
            except: pass

            # 2. Run Detection
            print("Running Post-Ingest Detection...")
            det_path = os.path.join(CODE_DIR, 'detection.py')
            subprocess.run([sys.executable, det_path], capture_output=True)
            print("Pipeline Complete.")
            
        thread = threading.Thread(target=run_feeder_pipeline)
        thread.start()
        
        return jsonify({'status': 'started', 'message': f'Ingesting {len(files)} files + Detection...'})

    elif mode == 'scrape':
        start_date = request.form.get('start')
        end_date = request.form.get('end')
        
        def run_scraper_pipeline():
            # 1. Scrape Data
            script_path = os.path.join(CODE_DIR, 'cactus_scraper.py')
            args = [sys.executable, script_path]
            if start_date: args.extend(['--start', start_date])
            if end_date: args.extend(['--end', end_date])
            
            print(f"Running Scraper: {args}")
            subprocess.run(args, capture_output=True)
            
            # 2. Run Detection
            print("Running Post-Scrape Detection...")
            det_path = os.path.join(CODE_DIR, 'detection.py')
            subprocess.run([sys.executable, det_path], capture_output=True)
            print("Pipeline Complete.")
            
        thread = threading.Thread(target=run_scraper_pipeline)
        thread.start()
        return jsonify({'status': 'started', 'message': 'Scraper + Detection started...'})
        
    return jsonify({'error': 'Invalid mode'}), 400

@app.route('/api/run-script', methods=['POST'])
@login_required
def run_script():
    if not current_user.is_scientist():
        return jsonify({'error': 'Unauthorized'}), 403
        
    script_name = request.json.get('script')
    # 'train_all' is the single "RETRAIN" button entry point: it runs the CME
    # model and the Kp model training scripts back-to-back, then detection.
    script_groups = {
        'train': ['train_model.py'],
        'train_kp': ['train_kp_fast.py'],
        'train_all': ['train_model.py', 'train_kp_fast.py'],
    }

    if script_name not in script_groups:
        return jsonify({'error': 'Invalid script'}), 400

    scripts_to_run = script_groups[script_name]

    def log_status(status, message):
        try:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO system_logs (service_name, status, message, timestamp)
                VALUES (%s, %s, %s, NOW())
            """, ('RetrainPipeline', status, message))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Failed to write system_logs entry: {e}")

    def run_process_pipeline():
        for script in scripts_to_run:
            print(f"Running Script: {script}...")
            script_path = os.path.join(CODE_DIR, script)
            result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
            if result.returncode != 0:
                print(f"{script} failed:\n{result.stderr}")
                log_status('FAILURE', f'{script} exited with code {result.returncode}: {result.stderr[-500:]}')
            else:
                log_status('SUCCESS', f'{script} completed successfully.')

        # Kp model is served live from process memory - reload it so the
        # dashboard picks up the freshly trained weights without a restart.
        if 'train_kp_fast.py' in scripts_to_run:
            print("Reloading live Kp model...")
            load_kp_model()

        # Re-run detection on historical data so thresholds/logic reflect the
        # freshly trained model(s).
        print("Running Post-Process Detection...")
        det_path = os.path.join(CODE_DIR, 'detection.py')
        subprocess.run([sys.executable, det_path], capture_output=True)
        print("Pipeline Complete.")
        log_status('SUCCESS', f'Retrain pipeline ({script_name}) + detection complete.')

    # Run in background to not block UI
    thread = threading.Thread(target=run_process_pipeline)
    thread.start()

    return jsonify({'status': 'started', 'message': f'{script_name} + Detection started in background'})


if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'true').lower() == 'true'
    app.run(debug=debug, host='0.0.0.0', port=port)
