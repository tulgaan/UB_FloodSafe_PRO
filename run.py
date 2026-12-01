"""CLI: python run.py --mode demo|real"""
import argparse
from src.pipeline import demo_layers,load_real_layers,risk_grid,analyze_buildings,export_outputs,make_routing_graph,propose_route
from shapely.geometry import Point
from src.pro import save_analysis_outputs, check_sources
import json
from pathlib import Path

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='UB FloodSafe: research/teaching demo, not an emergency tool')
    parser.add_argument('--mode',choices=['demo','real'],default='demo')
    parser.add_argument('--raw',default='data/raw')
    parser.add_argument('--output',default='outputs')
    args=parser.parse_args()
    layers=demo_layers() if args.mode=='demo' else load_real_layers(args.raw)
    grid=risk_grid(layers,args.mode,args.raw)
    buildings=analyze_buildings(layers,grid)
    export_outputs(layers,grid,buildings,args.output)
    save_analysis_outputs(layers,grid,buildings,args.output)
    G=make_routing_graph(layers['roads'],grid)
    route_record={'status':'not_calculated','note':'No connected path or insufficient road graph'}
    if len(G)>1:
        try:
            nodes=list(G.nodes);a=Point(nodes[0]);b=Point(nodes[-1])
            r,length=propose_route(G,a,b)
            route_record={'status':'example_only','length_m':length,'note':'Educational weighted shortest-path; NOT safe evacuation guidance'}
        except Exception as e:route_record={'status':'unavailable','reason':str(e)}
    Path(args.output,'route_example.json').write_text(json.dumps(route_record,ensure_ascii=False,indent=2),encoding='utf8')
    print('Mode:',args.mode)
    print('Buildings:',len(buildings))
    print('Saved GeoTIFF + building CSV + provenance to:',args.output)
    print('Network nodes:',G.number_of_nodes())
    print('Map:',Path(args.output,'risk_map.html').resolve())
    print('Route:',route_record)
