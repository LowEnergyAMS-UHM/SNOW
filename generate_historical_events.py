"""   Maps, station charts and station tables for the historical solar neutron events.  """

import argparse

import solar_neutron_response as model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Outputs for the historical solar neutron events.")
    p.add_argument("--response-model", choices=tuple(model.MODEL_DEFAULTS), default="shibata",
                   help="shibata (default) or artamonov")
    model.use_response_model(p.parse_args().response_model)
    model.generate_historical_event_plots()
