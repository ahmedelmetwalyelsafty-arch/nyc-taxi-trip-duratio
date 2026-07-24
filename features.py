"""
features.py
------------
Shared feature-engineering logic for the NYC Taxi Trip Duration project.

Kept in its own module (rather than copy-pasted into the EDA notebook and the
training script) so that both artifacts are guaranteed to compute features the
same way. This is imported by:
  - eda_nyc_taxi.ipynb   (to demonstrate/validate feature behaviour)
  - train_model.py       (to build the real training pipeline)
  - predict.py           (to build features for new/unseen data at inference)

Design principle: every function here only uses information that is available
at prediction time (pickup location, dropoff location, pickup timestamp,
vendor, passenger count). Nothing here uses trip_duration itself, so there is
no risk of target leakage.
"""

import numpy as np
import pandas as pd

# Approximate bounding box for the NYC metro area (generous, catches Newark/
# JFK/LGA/EWR while still excluding GPS glitches that land the point in
# another state or in the ocean).
NYC_LAT_MIN, NYC_LAT_MAX = 40.4, 41.1
NYC_LON_MIN, NYC_LON_MAX = -74.4, -73.5

# Approximate terminal coordinates for the three major NYC-area airports.
# Used to build "is this an airport trip" indicator features, since airport
# trips have a very different duration profile (flat-rate long hauls, drop-off
# queueing, highway legs) than the typical short in-borough trip.
AIRPORTS = {
    "jfk": (40.6413, -73.7781),
    "lga": (40.7769, -73.8740),
    "ewr": (40.6895, -74.1745),
}
AIRPORT_RADIUS_KM = 2.0

EARTH_RADIUS_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in kilometers between two lat/lon points.

    Vectorized: accepts scalars or pandas/numpy arrays of equal shape.
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def manhattan_km(lat1, lon1, lat2, lon2):
    """Approximate 'taxicab' distance: sum of the pure lat and pure lon legs.

    NYC's avenue/street grid means a straight-line (haversine) distance
    understates real travel distance for cross-town trips. This proxy is
    closer to what a car actually drives.
    """
    lat_leg = haversine_km(lat1, lon1, lat2, lon1)
    lon_leg = haversine_km(lat2, lon1, lat2, lon2)
    return lat_leg + lon_leg


def bearing_deg(lat1, lon1, lat2, lon2):
    """Initial compass bearing (0-360 deg) from pickup to dropoff.

    Captures directionality (e.g. into Manhattan vs. out to the boroughs)
    that raw coordinates alone don't expose to a linear model.
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dlambda = np.radians(lon2 - lon1)
    x = np.sin(dlambda) * np.cos(phi2)
    y = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(dlambda)
    brng = np.degrees(np.arctan2(x, y))
    return (brng + 360.0) % 360.0


def _near_airport(lat, lon, name):
    a_lat, a_lon = AIRPORTS[name]
    return haversine_km(lat, lon, a_lat, a_lon) <= AIRPORT_RADIUS_KM


def add_datetime_features(df):
    """Derive calendar/time-of-day features from pickup_datetime.

    hour / dayofweek / month / is_weekend / is_rush_hour all reflect real,
    well-documented NYC traffic patterns (rush-hour congestion, lighter
    weekend daytime traffic, etc.) and are available at prediction time.
    """
    dt = pd.to_datetime(df["pickup_datetime"])
    df["hour"] = dt.dt.hour
    df["dayofweek"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df["is_rush_hour"] = dt.dt.hour.isin([7, 8, 9, 16, 17, 18]).astype(int)
    df["is_overnight"] = dt.dt.hour.isin([0, 1, 2, 3, 4, 5]).astype(int)
    return df


def add_geo_features(df):
    """Derive distance/direction/airport features from pickup & dropoff coords."""
    df["dist_haversine_km"] = haversine_km(
        df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude
    )
    df["dist_manhattan_km"] = manhattan_km(
        df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude
    )
    df["bearing_deg"] = bearing_deg(
        df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude
    )
    # log1p of distance: trip duration scales roughly log-linearly with
    # distance (short trips dominated by fixed overhead - stops, turns -
    # while very long trips are close to highway-speed and sub-linear).
    df["log_dist_haversine"] = np.log1p(df["dist_haversine_km"])

    for name in AIRPORTS:
        df[f"pickup_{name}"] = _near_airport(df.pickup_latitude, df.pickup_longitude, name).astype(int)
        df[f"dropoff_{name}"] = _near_airport(df.dropoff_latitude, df.dropoff_longitude, name).astype(int)
    df["is_airport_trip"] = (
        df[[f"pickup_{n}" for n in AIRPORTS]].max(axis=1)
        | df[[f"dropoff_{n}" for n in AIRPORTS]].max(axis=1)
    ).astype(int)
    return df


def add_location_clusters(df, kmeans_pickup=None, kmeans_dropoff=None, n_clusters=25, fit=False, random_state=42):
    """Assign pickup/dropoff points to geographic clusters (proxy for 'zone').

    Raw lat/lon is continuous and hard for a linear model (Ridge) to exploit
    beyond a global linear trend. Clustering coordinates into ~25 zones and
    treating the cluster id as a *categorical* feature lets a linear model
    pick up neighborhood-level effects (e.g. Midtown vs. outer-borough
    baseline durations) through one-hot encoding, without adding a nonlinear
    model.

    If fit=True, fits new KMeans models on this df's coordinates and returns
    (df, kmeans_pickup, kmeans_dropoff). If fit=False, the caller must pass in
    already-fitted kmeans_pickup/kmeans_dropoff (fit only on training data) so
    that validation/test data reuses the exact same zone boundaries.
    """
    from sklearn.cluster import KMeans

    if fit:
        kmeans_pickup = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        kmeans_pickup.fit(df[["pickup_latitude", "pickup_longitude"]])
        kmeans_dropoff = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        kmeans_dropoff.fit(df[["dropoff_latitude", "dropoff_longitude"]])

    df["pickup_cluster"] = kmeans_pickup.predict(df[["pickup_latitude", "pickup_longitude"]])
    df["dropoff_cluster"] = kmeans_dropoff.predict(df[["dropoff_latitude", "dropoff_longitude"]])
    return df, kmeans_pickup, kmeans_dropoff


def build_features(df, kmeans_pickup=None, kmeans_dropoff=None, fit_clusters=False, n_clusters=25):
    """Run the full feature-engineering pipeline on a raw taxi dataframe.

    Returns the augmented dataframe plus the (possibly newly-fitted) cluster
    models, so training can fit clusters once and re-use them for val/test.
    """
    df = df.copy()
    df = add_datetime_features(df)
    df = add_geo_features(df)
    df, kmeans_pickup, kmeans_dropoff = add_location_clusters(
        df, kmeans_pickup, kmeans_dropoff, n_clusters=n_clusters, fit=fit_clusters
    )
    return df, kmeans_pickup, kmeans_dropoff


def filter_training_outliers(df, max_duration_s=10800, max_dist_km=100):
    """Remove data-error rows from TRAINING data only.

    Rationale (see EDA notebook for the full analysis):
      - A small number of trips have durations of many hours (up to 24h) with
        ordinary short in-city distances. These are near-certainly meter/GPS
        logging errors, not genuine trips, and they sit far out in the tail
        of a heavy-tailed target. Left in, they dominate the squared-error
        loss and distort the fitted coefficients without adding real signal.
      - A handful of rows have pickup/dropoff coordinates far outside the NYC
        metro area (GPS glitches), which corrupts the distance features.
      - We only ever filter the TRAINING split. Validation and test are left
        completely untouched, since the model must be evaluated on data as it
        actually arrives, outliers included.
    """
    n_before = len(df)
    mask = (
        (df["trip_duration"] <= max_duration_s)
        & (df["trip_duration"] >= 10)
        & (df["dist_haversine_km"] <= max_dist_km)
        & (df["pickup_latitude"].between(NYC_LAT_MIN, NYC_LAT_MAX))
        & (df["pickup_longitude"].between(NYC_LON_MIN, NYC_LON_MAX))
        & (df["dropoff_latitude"].between(NYC_LAT_MIN, NYC_LAT_MAX))
        & (df["dropoff_longitude"].between(NYC_LON_MIN, NYC_LON_MAX))
    )
    filtered = df.loc[mask].reset_index(drop=True)
    n_removed = n_before - len(filtered)
    print(f"filter_training_outliers: removed {n_removed}/{n_before} rows "
          f"({n_removed / n_before:.2%}) flagged as data errors")
    return filtered


NUMERIC_FEATURES = [
    "dist_haversine_km",
    "log_dist_haversine",
    "dist_manhattan_km",
    "bearing_deg",
]

CATEGORICAL_FEATURES = [
    "dayofweek",
    "month",
    "hour",
    "passenger_count",
    "vendor_id",
    "store_and_fwd_flag",
    "is_weekend",
    "is_rush_hour",
    "is_overnight",
    "is_airport_trip",
    "pickup_cluster",
    "dropoff_cluster",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
