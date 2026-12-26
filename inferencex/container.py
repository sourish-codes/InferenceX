"""Container entry point: explicitly use Compose's loopback-only host publication."""
import uvicorn
from .api import create_app
if __name__=="__main__":uvicorn.run(create_app(),host="0.0.0.0",port=8008,access_log=False)
