from detection import version_url   
import requests
import re

    
def parse_versions(self):
    self.version = "10.0.0"
    self.least_acceptable_version = "0.0.0"

    bt.logging.info(f"Parsing versions...")
    response = requests.get(version_url)
    bt.logging.info(f"Response: {response.status_code}")
    if response.status_code == 200:
        content = response.text

        version_pattern = r"__version__\s*=\s*['\"]([^'\"]+)['\"]"
        least_acceptable_version_pattern = r"__least_acceptable_version__\s*=\s*['\"]([^'\"]+)['\"]"

        try:
            version = re.search(version_pattern, content).group(1)
            least_acceptable_version = re.search(least_acceptable_version_pattern, content).group(1)
        except AttributeError as e:
            bt.logging.error(f"While parsing versions got error: {e}")
            return

        self.version = version
        self.least_acceptable_version = least_acceptable_version
    return

parse_versions()
