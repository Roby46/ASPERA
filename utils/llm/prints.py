def print_config_info(cfg):
    print("\n" + "=" * 80)
    print("CONFIGURATION INFO")
    print("=" * 80)

    print(f"DATASET:         {cfg['dataset']}")
    print(f"NAME:            {cfg['name']}")
    print(f"WINDOW ID:       {cfg['window_id']}")
    print(f"WINDOW START:    {cfg['window_start']}")
    print(f"WINDOW END:      {cfg['window_end']}")

    meta = cfg["labels"]

    print("\nANOMALY INFO")
    print(f"  presence:      {meta['anomaly_presence']}")
    print(f"  count:         {meta['anomaly_count']}")

    print("  segments:")
    if len(meta["anomalies_info"]) == 0:
        print(" none")
    else:
        for k, v in meta["anomalies_info"].items():
            length = meta["anomaly_length"][k]
            print(f"    anomaly {k}: [{v[0]}, {v[1]}] "
                  f"(length={length})")

    # -----------------------
    # TSB-U specific
    # -----------------------
    if "auc_pr_self_score" in meta:
        print("\nTSB-U INFO")
        print(f"  auc_pr_self_score: {meta['auc_pr_self_score']}")

    # -----------------------
    # SHAD specific
    # -----------------------
    if "sampled_dimensions" in meta:
        print("\nSHAD INFO")
        print(f"  sampled dimensions ({len(meta['sampled_dimensions'])}):")
        print(f"    {meta['sampled_dimensions']}")

        print("  anomaly dimensions:")
        if len(meta["anomaly_dimensions"]) == 0:
            print("    none")
        else:
            for k, dims in meta["anomaly_dimensions"].items():
                print(
                    f"    anomaly {k}: "
                    f"{dims} "
                    f"(n={len(dims)})"
                )

        print(
            "  num anomaly dimensions:",
            meta["num_anomaly_dimensions"]
        )

    print("=" * 80)


