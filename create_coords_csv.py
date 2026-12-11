#!/usr/bin/env python3
"""
Create coordinates CSV from country folder structure.
Uses country centroids as approximate coordinates for each image.
"""
import argparse
import os
import pandas as pd
from pathlib import Path

# Country centroids (approximate lat/lon for each country)
COUNTRY_CENTROIDS = {
    "Aland": (60.1785, 19.9156),
    "Albania": (41.1533, 20.1683),
    "American Samoa": (-14.2710, -170.1322),
    "Andorra": (42.5462, 1.6016),
    "Antarctica": (-75.2500, 0.0000),
    "Argentina": (-38.4161, -63.6167),
    "Armenia": (40.0691, 45.0382),
    "Australia": (-25.2744, 133.7751),
    "Austria": (47.5162, 14.5501),
    "Bangladesh": (23.6850, 90.3563),
    "Belarus": (53.7098, 27.9534),
    "Belgium": (50.5039, 4.4699),
    "Bermuda": (32.3078, -64.7505),
    "Bhutan": (27.5142, 90.4336),
    "Bolivia": (-16.2902, -63.5887),
    "Botswana": (-22.3285, 24.6849),
    "Brazil": (-14.2350, -51.9253),
    "Bulgaria": (42.7339, 25.4858),
    "Cambodia": (12.5657, 104.9910),
    "Canada": (56.1304, -106.3468),
    "Chile": (-35.6751, -71.5430),
    "China": (35.8617, 104.1954),
    "Colombia": (4.5709, -74.2973),
    "Costa Rica": (9.7489, -83.7534),
    "Croatia": (45.1000, 15.2000),
    "Curacao": (12.1696, -68.9900),
    "Czechia": (49.8175, 15.4730),
    "Denmark": (56.2639, 9.5018),
    "Dominican Republic": (18.7357, -70.1627),
    "Ecuador": (-1.8312, -78.1834),
    "Egypt": (26.8206, 30.8025),
    "Estonia": (58.5953, 25.0136),
    "Eswatini": (-26.5225, 31.4659),
    "Faroe Islands": (61.8926, -6.9118),
    "Finland": (61.9241, 25.7482),
    "France": (46.2276, 2.2137),
    "Germany": (51.1657, 10.4515),
    "Ghana": (7.9465, -1.0232),
    "Gibraltar": (36.1408, -5.3536),
    "Greece": (39.0742, 21.8243),
    "Greenland": (71.7069, -42.6043),
    "Guam": (13.4443, 144.7937),
    "Guatemala": (15.7835, -90.2308),
    "Hong Kong": (22.3193, 114.1694),
    "Hungary": (47.1625, 19.5033),
    "Iceland": (64.9631, -19.0208),
    "India": (20.5937, 78.9629),
    "Indonesia": (-0.7893, 113.9213),
    "Iraq": (33.2232, 43.6793),
    "Ireland": (53.4129, -8.2439),
    "Isle of Man": (54.2361, -4.5481),
    "Israel": (31.0461, 34.8516),
    "Italy": (41.8719, 12.5674),
    "Japan": (36.2048, 138.2529),
    "Jersey": (49.2144, -2.1313),
    "Jordan": (30.5852, 36.2384),
    "Kenya": (-0.0236, 37.9062),
    "Kyrgyzstan": (41.2044, 74.7661),
    "Laos": (19.8563, 102.4955),
    "Latvia": (56.8796, 24.6032),
    "Lebanon": (33.8547, 35.8623),
    "Lesotho": (-29.6099, 28.2336),
    "Lithuania": (55.1694, 23.8813),
    "Luxembourg": (49.8153, 6.1296),
    "Macao": (22.1987, 113.5439),
    "Madagascar": (-18.7669, 46.8691),
    "Malaysia": (4.2105, 101.9758),
    "Malta": (35.9375, 14.3754),
    "Martinique": (14.6415, -61.0242),
    "Mexico": (23.6345, -102.5528),
    "Monaco": (43.7384, 7.4246),
    "Mongolia": (46.8625, 103.8467),
    "Montenegro": (42.7087, 19.3744),
    "Mozambique": (-18.6657, 35.5296),
    "Myanmar": (21.9162, 95.9560),
    "Nepal": (28.3949, 84.1240),
    "Netherlands": (52.1326, 5.2913),
    "New Zealand": (-40.9006, 174.8860),
    "Nigeria": (9.0820, 8.6753),
    "Northern Mariana Islands": (15.0979, 145.6739),
    "North Macedonia": (41.6086, 21.7453),
    "Norway": (60.4720, 8.4689),
    "Pakistan": (30.3753, 69.3451),
    "Palestine": (31.9522, 35.2332),
    "Paraguay": (-23.4425, -58.4438),
    "Peru": (-9.1900, -75.0152),
    "Philippines": (12.8797, 121.7740),
    "Pitcairn Islands": (-25.0667, -130.1000),
    "Poland": (51.9194, 19.1451),
    "Portugal": (39.3999, -8.2245),
    "Puerto Rico": (18.2208, -66.5901),
    "Qatar": (25.9304, 51.2363),
    "Reunion": (-21.1151, 55.5364),
    "Romania": (45.9432, 24.9668),
    "Russia": (61.5240, 105.3188),
    "San Marino": (43.9424, 12.4578),
    "Senegal": (14.4974, -14.4524),
    "Serbia": (44.0165, 21.0059),
    "Singapore": (1.3521, 103.8198),
    "Slovakia": (48.6690, 19.6990),
    "Slovenia": (46.1512, 14.9955),
    "South Africa": (-30.5595, 22.9375),
    "South Georgia and South Sandwich Islands": (-54.4296, -36.5879),
    "South Korea": (35.9078, 127.7669),
    "South Sudan": (6.8770, 31.3070),
    "Spain": (40.4637, -3.7492),
    "Sri Lanka": (7.8731, 80.7718),
    "Svalbard and Jan Mayen": (77.5536, 23.6703),
    "Sweden": (60.1282, 18.6435),
    "Switzerland": (46.8182, 8.2275),
    "Taiwan": (23.6978, 120.9605),
    "Tanzania": (-6.3690, 34.8888),
    "Thailand": (15.8700, 100.9925),
    "Tunisia": (33.8869, 9.5375),
    "Turkey": (38.9637, 35.2433),
    "Uganda": (1.3733, 32.2903),
    "Ukraine": (48.3794, 31.1656),
    "United Arab Emirates": (23.4241, 53.8478),
    "United Kingdom": (55.3781, -3.4360),
    "United States": (37.0902, -95.7129),
    "Uruguay": (-32.5228, -55.7658),
    "US Virgin Islands": (18.3381, -64.8963),
    "Venezuela": (6.4238, -66.5897),
    "Vietnam": (14.0583, 108.2772),
}

def main():
    default_root = (
        Path(__file__).resolve().parent
        / "data"
        / "geolocation-geoguessr-images-50k"
        / "compressed_dataset"
    )
    parser = argparse.ArgumentParser(description="Create coordinates CSV from country folder structure.")
    parser.add_argument("--data-root", type=Path, default=default_root, help="Path to compressed_dataset directory")
    args = parser.parse_args()
    data_root = args.data_root

    if not data_root.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_root}\n"
            "Pass --data-root /path/to/compressed_dataset if stored elsewhere."
        )
    
    rows = []
    missing_countries = []
    
    for country_dir in sorted(data_root.iterdir()):
        if not country_dir.is_dir():
            continue
        
        country = country_dir.name
        centroid = COUNTRY_CENTROIDS.get(country)
        
        if centroid is None:
            missing_countries.append(country)
            print(f"WARNING: No centroid for country: {country}")
            continue
        
        lat, lon = centroid
        
        for img_file in country_dir.iterdir():
            if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                # Use filename without extension as image_id
                image_id = img_file.stem
                rows.append({
                    'image_id': image_id,
                    'lat': lat,
                    'lon': lon,
                    'country': country,
                    'rel_path': str(img_file.relative_to(data_root))
                })
    
    if missing_countries:
        print(f"\nCountries without centroids ({len(missing_countries)}):")
        for c in missing_countries:
            print(f"  {c}")
    
    df = pd.DataFrame(rows)
    print(f"\nTotal images: {len(df)}")
    print(f"Countries covered: {df['country'].nunique()}")
    print(f"Lat range: [{df['lat'].min():.4f}, {df['lat'].max():.4f}]")
    print(f"Lon range: [{df['lon'].min():.4f}, {df['lon'].max():.4f}]")
    
    # Save full coordinates CSV
    output_path = data_root / "coordinates.csv"
    df.to_csv(output_path, index=False)
    print(f"\nSaved coordinates to: {output_path}")
    
    return df


if __name__ == "__main__":
    main()