import sys
import os
import pandas as pd
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import logging
from datetime import datetime, timedelta
# from config.connections.denodo_connection import DenodoConnector
from src.writer.data_writer import DataWriter
from utils.directory_manager import Directory
from config.config_loader import ConfigLoader
# connector = DenodoConnector()
writer = DataWriter()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)   

# puller = PullData(connector=connector)
# df_dict = puller.pull(data_source='denodo')

# for key, df in df_dict.items():
#     file_name = f"data/{key}_data.parquet.gzip"
#     df.to_parquet(file_name, compression='gzip', index=False)
# logger.info("All DataFrames have been saved to compressed Parquet files.")
config = ConfigLoader.load_config()
directory = Directory()
data_path = os.path.join(directory.dumps_root, config['data_queries']['test_file'])
future_time = datetime.now() + timedelta(hours=2)
today_str = future_time.strftime("%y%m%d")
filename = f"AML_ADLS_TEST_{today_str}.csv"

data = pd.read_csv(data_path)
writer.write_to_adls(
                    df= data,
                    file_system_name = config['adls_path']['file_system_name'],
                    directory_name = config['adls_path']['directory_name'],
                    file_name=filename)
