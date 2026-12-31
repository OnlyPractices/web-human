"""One file with the final surface and all cameras, and a readable cameras.json."""

from .fit import *

if __name__ == "__main__":
    z = dict(np.load(WK / "fit_joint.npz"))
    z["p"] = np.load(WK / "high.npz")["p"]
    np.savez(WK / "fit_high.npz", **z)
    q = json.loads((WK / "fit_joint.json").read_text())
    out = {}
    for i, n in enumerate(NAMES):
        c = z["cams"][i]
        R = rot(*c[:3])
        out[n] = dict(
            head_yaw_deg=round(float(c[0]), 2),
            head_pitch_deg=round(float(c[1]), 2),
            head_roll_deg=round(float(c[2]), 2),
            torso_yaw_deg=round(float(c[0] - np.degrees(z["tor"][i][2])), 2),
            camera_position=np.round(CENTER - R.T @ np.array([c[3], c[4], np.exp(c[5])]), 5).tolist(),
            world_to_camera_rows=np.round(R, 6).tolist(),
            match_error_px_median_and_count={a: b for a, b in q[n].items() if a != "yaw_pitch_roll"},
        )
    info = dict(
        image_size=list(FULL),
        focal_px=round(float(z["foc"]) * FULL[1], 2),
        photo_view=NAMES[PV],
        axes="+x face, +y subject's left, +z up; camera rows are x right, y down, z forward",
        note="yaw is the azimuth of the camera seen from the head, positive towards the subject's left",
        views=out,
    )
    (D / "cameras.json").write_text(json.dumps(info, indent=1))
    print({n: v["head_yaw_deg"] for n, v in out.items()})
