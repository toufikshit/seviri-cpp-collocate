"""Three calls: download, extract, plot. Credentials: env CMSAF_USER/CMSAF_PASSWORD or a netrc entry."""
import seviri_cpp_collocate as scc

if __name__ == "__main__":  # needed on Windows: extraction uses a process pool
    # 1) one hour of an order (members fetched over HTTP ranges, verified, resumable)
    scc.download("ORD73004", "cmsaf_data", start="2022-01-12T12:00", end="2022-01-12T12:45")
    # 2) points and CML paths, all scenes in parallel; parallax='sensitivity' needs no CTH
    summary = scc.extract("cmsaf_data/scenes", "out", points="sites_example.csv", cmls="cmls_example.csv",
                          parallax="sensitivity", neighbourhood=True)
    print(summary["points_file"], summary["cmls_file"])
    # 3) map
    scc.plot("out/points.nc", scene="cmsaf_data/scenes/CPPin20220112120000405SVMSGI1MD.nc", out="sites.png")
