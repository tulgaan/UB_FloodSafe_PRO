"""Download real historical rainfall for UB FloodSafe without opening the web UI."""
import argparse
from src.rainfall import fetch_era5_land, fetch_nasa_imerg

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Historical observed-estimate/reanalysis rainfall downloader')
    parser.add_argument('--source',choices=['era5-land','imerg'],default='era5-land')
    parser.add_argument('--start',default='2023-07-01')
    parser.add_argument('--end',default='2023-07-10')
    parser.add_argument('--raw',default='data/raw')
    args=parser.parse_args()
    fn=fetch_era5_land if args.source=='era5-land' else fetch_nasa_imerg
    def report(i,n):print(f'{i}/{n} completed',flush=True)
    result=fn(args.start,args.end,args.raw,progress=report)
    print('Saved precipitation GeoTIFF + metadata:',result['source'],flush=True)
