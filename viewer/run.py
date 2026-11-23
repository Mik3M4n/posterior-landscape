"""Launch with: python run.py"""
import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Posterior Landscape Viewer")
    parser.add_argument("--host",default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--data",default=str(Path(__file__).parent/"temporary_sessions"))
    args=parser.parse_args()
    os.environ["LANDSCAPE_VIEWER_DATA"]=str(Path(args.data).resolve())
    import uvicorn
    print(f"Open http://{args.host}:{args.port} in your browser.")
    uvicorn.run("landscape_viewer.app:app",host=args.host,port=args.port,workers=1,access_log=False,proxy_headers=True,forwarded_allow_ips=os.environ.get("FORWARDED_ALLOW_IPS","127.0.0.1"))
