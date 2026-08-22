from urllib.parse import urlparse
import ipaddress


# Known URL shortening services
SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "goo.gl",
    "t.co",
    "is.gd",
    "ow.ly",
    "buff.ly"
}


def extract_features(url):

    # Parse the URL
    parsed_url = urlparse(url)

    # Get hostname
    hostname = parsed_url.hostname

    # Safety check
    if hostname is None:
        hostname = ""

    print("URL:", url)
    print("Hostname:", hostname)

    # -------------------------------------------------
    # Feature 1: having_IP_Address
    # -------------------------------------------------

    try:
        ipaddress.ip_address(hostname)
        having_ip_address = 1
    except ValueError:
        having_ip_address = -1

    print("Having IP Address:", having_ip_address)


    # -------------------------------------------------
    # Feature 2: URL_Length
    # -------------------------------------------------

    url_length = len(url)

    if url_length < 54:
        url_length_feature = -1
    elif url_length <= 75:
        url_length_feature = 0
    else:
        url_length_feature = 1

    print("URL Length:", url_length)
    print("URL Length Feature:", url_length_feature)


    # -------------------------------------------------
    # Feature 3: Shortining_Service
    # -------------------------------------------------

    shortening_service = (
        1 if hostname.lower() in SHORTENER_DOMAINS else -1
    )

    print("Shortening Service:", shortening_service)


    # -------------------------------------------------
    # Feature 4: having_At_Symbol
    # -------------------------------------------------

    having_at_symbol = 1 if "@" in url else -1

    print("Having @ Symbol:", having_at_symbol)


    # -------------------------------------------------
    # Feature 5: double_slash_redirecting
    # -------------------------------------------------

    url_without_protocol = (
        url.replace("https://", "")
           .replace("http://", "")
    )

    double_slash_redirecting = (
        1 if "//" in url_without_protocol else -1
    )

    print(
        "Double Slash Redirecting:",
        double_slash_redirecting
    )


    # -------------------------------------------------
    # Feature 6: Prefix_Suffix
    # -------------------------------------------------

    prefix_suffix = 1 if "-" in hostname else -1

    print("Prefix/Suffix:", prefix_suffix)


    # -------------------------------------------------
    # Feature 7: having_Sub_Domain
    # -------------------------------------------------

    parts = hostname.split(".")

    if len(parts) <= 2:
        having_sub_domain = -1
    elif len(parts) == 3:
        having_sub_domain = 0
    else:
        having_sub_domain = 1

    print("Having Sub-domain:", having_sub_domain)


    # -------------------------------------------------
    # Feature 8: SSLfinal_State
    # -------------------------------------------------

    if parsed_url.scheme.lower() == "https":
        sslfinal_state = 1
    else:
        sslfinal_state = -1

    print("SSLfinal_State:", sslfinal_state)


    # -------------------------------------------------
    # Feature 9: port
    # -------------------------------------------------

    try:
        url_port = parsed_url.port
    except ValueError:
        url_port = None

    if url_port is None:
        port_feature = -1
    elif url_port in [80, 443]:
        port_feature = -1
    else:
        port_feature = 1

    print("Port Feature:", port_feature)


    # -------------------------------------------------
    # Feature 10: HTTPS_token
    # -------------------------------------------------

    if "https" in hostname.lower():
        https_token = 1
    else:
        https_token = -1

    print("HTTPS Token:", https_token)


    # -------------------------------------------------
    # Create final feature vector
    # -------------------------------------------------

    features = [
        having_ip_address,
        url_length_feature,
        shortening_service,
        having_at_symbol,
        double_slash_redirecting,
        prefix_suffix,
        having_sub_domain,
        sslfinal_state,
        port_feature,
        https_token
    ]

    return features


# -------------------------------------------------
# Test the feature extractor
# -------------------------------------------------

if __name__ == "__main__":
    url = "https://example.com/login"

    features = extract_features(url)

    print("\nFeature Vector:")
    print(features)

    print("\nNumber of Features:")
    print(len(features))