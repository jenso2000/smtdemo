import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import json
import uuid
import os
from heapq import heappush, heappop
from itertools import count
import matplotlib.patches as mpatches
import random
from datetime import datetime, time as dt_time, timedelta
from matplotlib.lines import Line2D
import matplotlib




st.set_page_config(page_title="Synchromodal Planner", layout="wide")

shipments_file = "shipments.json"

def load_shipments():
    if not os.path.exists(shipments_file):
        with open(shipments_file, "w") as f:
            json.dump({}, f)
    with open(shipments_file, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return {}

def save_shipments(shipments):
    with open(shipments_file, "w") as f:
        json.dump(shipments, f, indent=2)

if 'shipments' not in st.session_state:
    st.session_state.shipments = load_shipments()

cargo_modes = {
    "pallets": {"road", "rail"},
    "containers": {"road", "rail", "barge"},
    "bulk": {"rail", "barge"}
}

optimization_goals = ["time", "cost", "co2"]

G = nx.MultiDiGraph()
edges = [
    ("Rotterdam", "Duisburg", "barge", 36, 600, 50),
    ("Rotterdam", "Duisburg", "rail", 18, 800, 80),
    ("Rotterdam", "Duisburg", "road", 12, 1000, 120),
    ("Rotterdam", "Venlo", "road", 10, 600, 110),
    ("Duisburg", "Cologne", "rail", 8, 400, 50),
    ("Duisburg", "Cologne", "road", 6, 500, 70),
    ("Venlo", "Cologne", "road", 4, 300, 50),
    ("Cologne", "Frankfurt", "rail", 10, 700, 60),
    ("Cologne", "Frankfurt", "road", 8, 900, 80),
    ("Frankfurt", "Nuremberg", "rail", 12, 900, 70),
    ("Frankfurt", "Nuremberg", "road", 10, 1100, 90),
    ("Cologne", "Nuremberg", "rail", 16, 1200, 100)
]

for u, v, mode, duration, cost, co2 in edges:
    G.add_edge(u, v, mode=mode, time=duration, cost=cost, co2=co2)

pos = {
    "Rotterdam": (0, 3),
    "Venlo": (1, 2),
    "Duisburg": (1, 3.5),
    "Cologne": (2, 2.8),
    "Frankfurt": (3, 2.2),
    "Nuremberg": (4, 2.5)
}

def a_star_multi(graph, source, target, cargo_type, goal, N=3):
    allowed_modes = cargo_modes[cargo_type]
    results = []
    counter = count()
    queue = [(0, next(counter), source, [])]
    visited = set()

    def heuristic(node):
        if node == target:
            return 0
        min_value = float('inf')
        for _, _, data in graph.edges(data=True):
            if data[goal] < min_value:
                min_value = data[goal]
        try:
            path_len = len(nx.shortest_path(graph.to_undirected(), node, target))
        except nx.NetworkXNoPath:
            path_len = 10
        return min_value * path_len / 2

    while queue and len(results) < N:
        score, _, node, path = heappop(queue)
        state = (node, tuple((d['from'], d['to'], d['mode']) for d in path))
        if state in visited:
            continue
        visited.add(state)

        if node == target:
            total_time = sum(d['time'] for d in path)
            total_cost = sum(d['cost'] for d in path)
            total_co2 = sum(d['co2'] for d in path)
            results.append((path, total_time, total_cost, total_co2))
            continue

        for u, v, _, data in graph.out_edges(node, keys=True, data=True):
            if data['mode'] not in allowed_modes:
                continue
            new_seg = dict(data)
            new_seg.update({'from': u, 'to': v})
            new_path = path + [new_seg]
            g_cost = sum(d[goal] for d in new_path)
            h_cost = heuristic(v)
            heappush(queue, (g_cost + h_cost, next(counter), v, new_path))

    # Sort by the optimization goal (time/cost/co2) ascending
    return sorted(results, key=lambda x: x[1])

tabs = st.tabs([
    "🚚 Plan Shipment",       # Truck for shipping/plan
    "📦 Manage Shipments",   # Box for shipment management (keep original)
    "🔗 Metadata Broker",    # Link/chain for metadata connection
    "📜 Data Contracts",     # Scroll or document for contracts
    "📥 Receive Data",       # Inbox tray for receiving data
    "📊 Monitor Shipment",   # Bar chart for monitoring/analytics
    "🌍 Real-time Context"    # Globe for real-time/global context
])
with tabs[0]:
    col1, col2 = st.columns([1, 2], gap="large")
    with col1:
        st.header("1. Plan Shipment")
        nodes = list(G.nodes)
        origin = st.selectbox("Origin", nodes, index=0)
        destination = st.selectbox("Destination", nodes, index=len(nodes)-1)
        cargo_type = st.selectbox("Cargo Type", list(cargo_modes.keys()), index=1)
        goal = st.selectbox("Optimization Goal", optimization_goals, index=1)
        max_paths = st.number_input("Max Paths to Show", min_value=1, max_value=5, value=3)
        

        col_pickup, col_delivery = st.columns(2)

        with col_pickup:
            st.markdown("### Pickup Window")
            # Default pickup window date and time
            default_pickup_date_start = (datetime.now() + timedelta(days=1)).date()
            default_pickup_time_start = dt_time(8, 0)  # 08:00
            default_pickup_date_end = (datetime.now() + timedelta(days=1)).date()
            default_pickup_time_end = dt_time(18, 0)  # 18:00

            pickup_date_start = st.date_input(
                "Pickup Start Date", 
                value=default_pickup_date_start, 
                key="pickup_date_start",
                help="Select the earliest pickup date"
            )
            pickup_time_start = st.time_input(
                "Pickup Start Time", 
                value=default_pickup_time_start, 
                key="pickup_time_start",
                help="Select the earliest pickup time"
            )
            pickup_date_end = st.date_input(
                "Pickup End Date", 
                value=default_pickup_date_end, 
                key="pickup_date_end",
                help="Select the latest pickup date"
            )
            pickup_time_end = st.time_input(
                "Pickup End Time", 
                value=default_pickup_time_end, 
                key="pickup_time_end",
                help="Select the latest pickup time"
            )

        with col_delivery:
            st.markdown("### Delivery Window")
            # Default delivery window date and time
            default_delivery_date_start = (pickup_date_start + timedelta(days=3))
            default_delivery_time_start = dt_time(8, 0)
            default_delivery_date_end = (pickup_date_start + timedelta(days=4))
            default_delivery_time_end = dt_time(18, 0)

            delivery_date_start = st.date_input(
                "Delivery Start Date", 
                value=default_delivery_date_start, 
                key="delivery_date_start",
                help="Select the earliest delivery date"
            )
            delivery_time_start = st.time_input(
                "Delivery Start Time", 
                value=default_delivery_time_start, 
                key="delivery_time_start",
                help="Select the earliest delivery time"
            )
            delivery_date_end = st.date_input(
                "Delivery End Date", 
                value=default_delivery_date_end, 
                key="delivery_date_end",
                help="Select the latest delivery date"
            )
            delivery_time_end = st.time_input(
                "Delivery End Time", 
                value=default_delivery_time_end, 
                key="delivery_time_end",
                help="Select the latest delivery time"
            )

        pickup_start = datetime.combine(pickup_date_start, pickup_time_start)
        pickup_end = datetime.combine(pickup_date_end, pickup_time_end)
        delivery_start = datetime.combine(delivery_date_start, delivery_time_start)
        delivery_end = datetime.combine(delivery_date_end, delivery_time_end)

        # Optional: Validate and show warnings
        if pickup_start >= pickup_end:
            st.error("Pickup window start must be before pickup window end.")
        if delivery_start >= delivery_end:
            st.error("Delivery window start must be before delivery window end.")
        if pickup_end > delivery_start:
            st.error("Pickup window must end before delivery window starts.")


        if origin != destination:
            paths = a_star_multi(G, origin, destination, cargo_type, goal, N=max_paths)

            if not paths:
                st.warning("No feasible paths found.")
            else:
                st.markdown("---")
                st.subheader("2. Route Options")

                for idx, (path, total_time, total_cost, total_co2) in enumerate(paths):
                    with st.expander(f"Plan {idx+1}: ⏱ {total_time}h | 💰 €{total_cost} | 🌱 {total_co2}kg"):
                        for seg_idx, seg in enumerate(path):
                            st.markdown(
                                f"**Segment {seg_idx}**: "
                                f"{seg['from']} ➝ {seg['to']} via **{seg['mode'].upper()}** | "
                                f"⏱ {seg['time']}h | 💰 €{seg['cost']} | 🌱 {seg['co2']}kg"
                            )
                st.subheader("3. Choose Main Plan")
                plan_idx = st.radio(
                    "Options:",
                    options=range(len(paths)),
                    format_func=lambda i: f"Plan {i+1}: ⏱ {paths[i][1]}h, €{paths[i][2]}, {paths[i][3]}kg CO₂"
                )

                selected_path = paths[plan_idx][0]

                st.markdown("---")
                st.subheader("4. Assign Backup Segments")
                backups = {}
                for seg_idx, seg in enumerate(selected_path):
                    u, v = seg['from'], seg['to']
                    alternatives = []
                    for u2, v2, _, data in G.out_edges(u, keys=True, data=True):
                        if v2 == v and data['mode'] in cargo_modes[cargo_type] and data['mode'] != seg['mode']:
                            alternatives.append((data['mode'], data['time'], data['cost'], data['co2']))
                    if alternatives:
                        options = ["None"] + [
                            f"{mode} ({t}h, €{c}, {z}kg)" 
                            for mode, t, c, z in sorted(alternatives)
                        ]
                        choice = st.selectbox(
                            f"Backup for {u} ➝ {v} via {seg['mode'].upper()}",
                            options,
                            key=f"b_{seg_idx}"
                        )
                        if choice != "None":
                            backups[seg_idx] = choice.split()[0]

                
                # Save with shipment data
                if st.button("Save Shipment"):
                    if pickup_start >= pickup_end:
                        st.error("Pickup window start must be before pickup window end.")
                    elif delivery_start >= delivery_end:
                        st.error("Delivery window start must be before delivery window end.")
                    elif pickup_end > delivery_start:
                        st.error("Pickup window must end before delivery window starts.")
                    else:
                        sid = str(uuid.uuid4())[:8]
                        st.session_state.shipments[sid] = {
                            "origin": origin,
                            "destination": destination,
                            "cargo_type": cargo_type,
                            "goal": goal,
                            "path": selected_path,
                            "backups": backups,
                            "status": "Planned",
                            "pickup_window": {
                                "start": pickup_start.isoformat(),
                                "end": pickup_end.isoformat()
                            },
                            "delivery_window": {
                                "start": delivery_start.isoformat(),
                                "end": delivery_end.isoformat()
                            }
                        }
                        save_shipments(st.session_state.shipments)
                        st.write(f"**Shipment ID:** `{sid}`")
                        st.success(f"Shipment {sid} saved!")

        else:
            st.warning("Select different origin and destination.")
    with col2:
        st.header("Network Map")
        fig, ax = plt.subplots(figsize=(10, 6))

        # Draw nodes uniformly as simple circles
        nx.draw_networkx_nodes(G, pos, node_color="#D6EAF8", node_size=700, ax=ax)
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=10)

        # Draw all edges faintly as background (gray thin lines)
        for u, v, data in G.edges(data=True):
            nx.draw_networkx_edges(
                G, pos,
                edgelist=[(u, v)],
                edge_color="lightgray",
                width=1,
                alpha=0.3,
                ax=ax
            )

        if 'selected_path' in locals():
            # Draw edges for each mode with different styles/colors but keep nodes simple
            def draw_mode_edges(path_edges, color, style, label, linewidth=2.5, arrow_size=12, rad=0.0):
                mode_edges = [(seg['from'], seg['to']) for seg in path_edges if seg['mode'] == label]
                if not mode_edges:
                    return
                nx.draw_networkx_edges(
                    G, pos,
                    edgelist=mode_edges,
                    edge_color=color,
                    style=style,
                    width=linewidth,
                    ax=ax,
                    arrowstyle='-|>',
                    arrowsize=arrow_size,
                    connectionstyle=f"arc3, rad={rad}"
                )

            draw_mode_edges(selected_path, color="red", style="solid", label="road")
            draw_mode_edges(selected_path, color="black", style="dashed", label="rail")
            draw_mode_edges(selected_path, color="blue", style="dotted", label="barge")

            # Draw backup edges with uniform style/color
            for seg_idx, backup_mode in backups.items():
                seg = selected_path[seg_idx]
                u, v = seg['from'], seg['to']
                for u2, v2, key, data in G.out_edges(u, keys=True, data=True):
                    if v2 == v and data['mode'] == backup_mode:
                        nx.draw_networkx_edges(
                            G, pos,
                            edgelist=[(u2, v2)],
                            edge_color="purple",        # uniform purple color
                            style="dashed",             # uniform dashed style
                            width=2,
                            ax=ax,
                            connectionstyle="arc3, rad=0.3",
                            arrowstyle='-|>',
                            arrowsize=10
                        )
                        break

        ax.set_title("Transport Corridor by Mode", fontsize=14)
        ax.axis("off")
        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], color='red', lw=3, label='Road'),
            Line2D([0], [0], color='black', lw=3, linestyle='dashed', label='Rail'),
            Line2D([0], [0], color='blue', lw=3, linestyle='dotted', label='Barge'),
            Line2D([0], [0], color='purple', lw=3, linestyle='dashed', label='Backup Segment'),
        ]
        ax.legend(handles=legend_elements, loc="upper left")
        st.pyplot(fig)


with tabs[1]:
    st.header("Manage Shipments")
    shipments = st.session_state.shipments
    if not shipments:
        st.info("No shipments stored yet.")
    else:
        for sid, shipment in shipments.items():
            with st.expander(f"Shipment `{sid}`"):
                col_left, col_right = st.columns([3, 2])  # Left bigger, right smaller

                with col_left:
                    st.markdown(f"### Shipment `{sid}`")
                    st.write(f"From **{shipment['origin']}** to **{shipment['destination']}**")
                    st.write(f"Cargo Type: **{shipment['cargo_type']}**")
                    st.write(f"Optimization Goal: **{shipment['goal']}**")

                    st.write("Route segments:")
                    for idx, seg in enumerate(shipment['path']):
                        st.markdown(
                            f"- Segment {idx}: {seg['from']} ➝ {seg['to']} via **{seg['mode'].upper()}** "
                            f"⏱ {seg['time']}h, 💰 €{seg['cost']}, 🌱 {seg['co2']}kg"
                        )

                    st.write("Backup segments:")
                    if shipment.get("backups"):
                        for idx, mode in shipment["backups"].items():
                            st.markdown(f"- Segment {idx}: backup mode **{mode.upper()}**")
                    else:
                        st.write("No backups assigned.")

                    # Shipment windows
                    pickup = shipment.get("pickup_window", {})
                    delivery = shipment.get("delivery_window", {})

                    if pickup and delivery:
                        from datetime import datetime

                        def format_dt(dt_str):
                            dt = datetime.fromisoformat(dt_str)
                            return dt.strftime("%Y-%m-%d %H:%M")

                        st.markdown(f"**Pickup Window:** {format_dt(pickup.get('start'))} to {format_dt(pickup.get('end'))}")
                        st.markdown(f"**Delivery Window:** {format_dt(delivery.get('start'))} to {format_dt(delivery.get('end'))}")
                    else:
                        st.write("No shipment time windows defined.")

                with col_right:
                    # Mini map plotting
                    fig, ax = plt.subplots(figsize=(6, 4))  # smaller figure

                    # Nodes involved in shipment path
                    nx.draw_networkx_nodes(G, pos, node_color="#AED6F1", node_size=200, ax=ax)


                    # Draw all edges faintly as background (light gray)
                    nx.draw_networkx_edges(G, pos, edgelist=G.edges(), edge_color="lightgray", width=0.8, alpha=0.2, ax=ax)
                    # Draw nodes labels
                    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)

                    # Draw shipment route edges colored by mode
                    mode_colors = {"road": "red", "rail": "black", "barge": "blue"}
                    mode_styles = {"road": "solid", "rail": "dashed", "barge": "dotted"}

                    for mode in mode_colors:
                        edges_of_mode = [(seg['from'], seg['to']) for seg in shipment['path'] if seg['mode'] == mode]
                        if edges_of_mode:
                            nx.draw_networkx_edges(
                                G, pos,
                                edgelist=edges_of_mode,
                                edge_color=mode_colors[mode],
                                style=mode_styles[mode],
                                width=1.5,
                                ax=ax,
                                arrowstyle='-|>',
                                arrowsize=8
                            )

                    # Draw backup edges if any
                    if shipment.get("backups"):
                        for seg_idx, backup_mode in shipment["backups"].items():
                            seg = shipment['path'][int(seg_idx)]
                            u, v = seg['from'], seg['to']
                            for u2, v2, _, data in G.out_edges(u, keys=True, data=True):
                                if v2 == v and data['mode'] == backup_mode:
                                    nx.draw_networkx_edges(
                                        G, pos,
                                        edgelist=[(u2, v2)],
                                        edge_color="purple",
                                        style="dashed",
                                        width=1.5,
                                        ax=ax,
                                        connectionstyle="arc3, rad=0.3",
                                        arrowstyle='-|>',
                                        arrowsize=8
                                    )
                                    break

                    ax.axis('off')
                    ax.set_title("Route Map", fontsize=9)
                    st.pyplot(fig)


with tabs[2]:
    DATA_AGREEMENTS_FILE = 'data_agreements.json'

    def load_contracts():
        if os.path.exists(DATA_AGREEMENTS_FILE):
            with open(DATA_AGREEMENTS_FILE, 'r') as f:
                return json.load(f).get("contracts", [])
        return []

    def save_contracts(contracts):
        with open(DATA_AGREEMENTS_FILE, 'w') as f:
            json.dump({"contracts": contracts}, f, indent=2)

    def find_contract(carrier, origin, destination, mode):
        contracts = load_contracts()
        for c in contracts:
            seg = c["segment"]
            if (
                c["carrier"] == carrier and
                seg["origin"].lower() == origin.lower() and
                seg["destination"].lower() == destination.lower() and
                seg["mode"].lower() == mode.lower()
            ):
                return c
        return None

    def accept_contract(carrier, origin, destination, mode, contract_id):
        contracts = load_contracts()
        existing = find_contract(carrier, origin, destination, mode)
        if existing:
            existing["status"] = "accepted"
            existing["timestamp"] = datetime.now().isoformat()
        else:
            contracts.append({
                "carrier": carrier,
                "segment": {
                    "origin": origin,
                    "destination": destination,
                    "mode": mode
                },
                "contractId": contract_id,
                "status": "accepted",
                "timestamp": datetime.now().isoformat()
            })
        save_contracts(contracts)

    def find_carriers_from_metadata_broker(segments, metadata_broker_data):
        result = {}
        for i, seg in enumerate(segments):
            matching_carriers = []
            for carrier_info in metadata_broker_data:
                carrier_name = carrier_info.get("carrier")
                for resource in carrier_info.get("resource_catalog", []):
                    seg_info = resource.get("segment", {})
                    if (
                        seg_info.get("origin").lower() == seg["from"].lower() and
                        seg_info.get("destination").lower() == seg["to"].lower() and
                        seg_info.get("mode").lower() == seg["mode"].lower()
                    ):
                        matching_carriers.append({
                            "carrier": carrier_name,
                            "resourceId": resource.get("resource_id"),
                            "negotiationEndpoint": seg_info.get("contractOffer", {}).get("negotiationEndpoint"),
                            "contractId": seg_info.get("contractOffer", {}).get("contractId")
                        })
            result[i] = matching_carriers
        return result

    st.header("5. Query Metadata Broker")

    shipments = st.session_state.get("shipments", {})
    if not shipments:
        st.info("No shipments stored yet to query.")
    else:
        shipment_ids = list(shipments.keys())
        selected_id = st.selectbox("Select Shipment to Query Carrier Data", shipment_ids, key="metadata_shipment_select")
        shipment = shipments[selected_id]
        segments = shipment['path']

        if 'metadata_broker_data' not in st.session_state:
            with open('metadata_broker.json') as f:
                st.session_state.metadata_broker_data = json.load(f)

        carriers_for_segments = find_carriers_from_metadata_broker(
            segments, st.session_state.metadata_broker_data
        )

        for seg_idx, seg in enumerate(segments):
            st.markdown(f"### Data Offering for Segment {seg_idx}: {seg['from']} ➝ {seg['to']} via **{seg['mode'].upper()}**")
            carriers = carriers_for_segments.get(seg_idx, [])

            if not carriers:
                st.info("_No carriers found for this segment._")
                continue

            # Display all carriers with details and interaction options
            st.markdown(f"**Available Data Offerings for Segment {seg_idx}:**")
            for carrier_idx, carrier in enumerate(carriers):
                contract = find_contract(carrier["carrier"], seg['from'], seg['to'], seg['mode'])
                status = contract["status"] if contract else "Not Negotiated"
                
                # Use an expander for each carrier to keep the UI clean
                with st.expander(f"Carrier {carrier_idx + 1}: {carrier['carrier']}", expanded=False):
                    st.markdown(f"- **Carrier Name**: {carrier['carrier']}")
                    st.markdown(f"- **Resource ID**: {carrier.get('resourceId', 'N/A')}")
                    if carrier.get("negotiationEndpoint"):
                        st.markdown(f"- **Contract Negotiation Endpoint**: {carrier['negotiationEndpoint']}")
                    st.markdown(f"- **Contract Status**: {status}")
                    st.markdown(f"- **Contract ID**: {carrier.get('contractId', 'N/A')}")
                    

                    if status == "Not Negotiated":
                        if st.button(
                            f"Negotiate & Accept Contract with {carrier['carrier']}",
                            key=f"neg_carrier_{seg_idx}_{carrier_idx}_{carrier['carrier']}"
                        ):
                            accept_contract(
                                carrier["carrier"],
                                seg['from'],
                                seg['to'],
                                seg['mode'],
                                carrier.get("contractId")
                            )
                            st.success(f"Contract accepted with {carrier['carrier']} for segment {seg_idx}")
                            st.rerun()
                


            
            
            
            




        
with tabs[3]:
    import streamlit as st
    import json
    import os

    DATA_AGREEMENTS_FILE = 'data_agreements.json'

    def load_contracts():
        if os.path.exists(DATA_AGREEMENTS_FILE):
            with open(DATA_AGREEMENTS_FILE, 'r') as f:
                return json.load(f).get("contracts", [])
        return []

    def save_contracts(contracts):
        with open(DATA_AGREEMENTS_FILE, 'w') as f:
            json.dump({"contracts": contracts}, f, indent=2)

    st.header("6. Contract Agreements")

    contracts = load_contracts()
    if not contracts:
        st.info("No contracts agreed yet.")
    else:
        for idx, c in enumerate(contracts):
            seg = c["segment"]
            with st.expander(f"Contract {idx + 1}: {c['carrier']} - {seg['origin']} ➝ {seg['destination']} ({seg['mode'].upper()})"):
                col1, col2 = st.columns([3, 2])
                with col1:
                    st.markdown(f"**Carrier:** {c['carrier']}")
                    st.markdown(f"**Data Resource:** API for: {seg['origin']} ➝ {seg['destination']} via **{seg['mode'].upper()}**")
                    st.markdown(f"**Policy:**")
                    st.markdown("_Policy details not provided._")
                with col2:
                    st.markdown(f"**Contract ID:** {c.get('contractId', 'N/A')}")
                    st.markdown(f"**Status:** {c.get('status', 'unknown')}")
                    st.markdown(f"**Agreed at:** {c.get('timestamp', 'N/A')}")
                    if st.button(f"Delete Contract {idx + 1}", key=f"delete_{idx}"):
                        contracts.pop(idx)
                        save_contracts(contracts)
                        st.success(f"Contract {idx + 1} deleted.")
                        st.rerun()  # Refresh UI
                st.markdown("---")



with tabs[4]:

    DATA_AGREEMENTS_FILE = 'data_agreements.json'
    shipments_file = "shipments.json"
    metadata_broker_file = "metadata_broker.json"

    def load_contracts():
        if os.path.exists(DATA_AGREEMENTS_FILE):
            with open(DATA_AGREEMENTS_FILE, 'r') as f:
                return json.load(f).get("contracts", [])
        return []

    def load_shipments():
        if os.path.exists(shipments_file):
            with open(shipments_file, "r") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return {}
        return {}

    def load_metadata_broker():
        if os.path.exists(metadata_broker_file):
            with open(metadata_broker_file, "r") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return []
        return []

    def save_shipments(shipments):
        with open(shipments_file, "w") as f:
            json.dump(shipments, f, indent=2)

    def find_carriers_from_metadata_broker(segments, metadata_broker_data):
        result = {}
        for i, seg in enumerate(segments):
            matching_carriers = []
            for carrier_info in metadata_broker_data:
                carrier_name = carrier_info.get("carrier")
                for resource in carrier_info.get("resource_catalog", []):
                    seg_info = resource.get("segment", {})
                    if (
                        seg_info.get("origin", "").lower() == seg["from"].lower() and
                        seg_info.get("destination", "").lower() == seg["to"].lower() and
                        seg_info.get("mode", "").lower() == seg["mode"].lower()
                    ):
                        matching_carriers.append({
                            "carrier": carrier_name,
                            "negotiationEndpoint": seg_info.get("contractOffer", {}).get("negotiationEndpoint"),
                            "contractId": seg_info.get("contractOffer", {}).get("contractId")
                        })
            result[i] = matching_carriers
        return result

    def simulate_carrier_data(contract, pickup_start, delivery_end, cargo_volume, priority):
        seg = contract["segment"]
        carrier = contract["carrier"]
        mode = seg["mode"].lower()

        segment_data = {
            ("rotterdam", "duisburg", "barge"): {"distance": 190, "transit_hours": 72},
            ("rotterdam", "duisburg", "rail"): {"distance": 190, "transit_hours": 18},
            ("rotterdam", "duisburg", "road"): {"distance": 190, "transit_hours": 12},
            ("rotterdam", "venlo", "road"): {"distance": 170, "transit_hours": 10},
            ("duisburg", "cologne", "rail"): {"distance": 80, "transit_hours": 8},
            ("duisburg", "cologne", "road"): {"distance": 80, "transit_hours": 6},
            ("venlo", "cologne", "road"): {"distance": 90, "transit_hours": 4},
            ("cologne", "frankfurt", "rail"): {"distance": 190, "transit_hours": 10},
            ("cologne", "frankfurt", "road"): {"distance": 190, "transit_hours": 8},
            ("frankfurt", "nuremberg", "rail"): {"distance": 230, "transit_hours": 12},
            ("frankfurt", "nuremberg", "road"): {"distance": 230, "transit_hours": 10},
            ("cologne", "nuremberg", "rail"): {"distance": 380, "transit_hours": 16}
        }

        carrier_modifiers = {
            "SBB Cargo International": {"rate_multiplier": 1.1, "base_capacity": 10},
            "EuroTrans Logistics": {"rate_multiplier": 1.0, "base_capacity": 12},
            "RiverLog Barge Services": {"rate_multiplier": 0.9, "base_capacity": 15},
            "InterFreight Solutions": {"rate_multiplier": 1.05, "base_capacity": 11},
        }
        modifier = carrier_modifiers.get(carrier, {"rate_multiplier": 1.0, "base_capacity": 12})

        base_rate_per_km = {"road": 1.5, "rail": 1.0, "barge": 0.8}
        rate = base_rate_per_km.get(mode, 1.2)

        key = (seg["origin"].lower(), seg["destination"].lower(), mode)
        dist_data = segment_data.get(key, {"distance": 100, "transit_hours": 24})
        distance = dist_data["distance"]
        transit_hours = dist_data["transit_hours"]

        priority_factor = 1.2 if priority == "High" else 1.0 if priority == "Medium" else 0.9
        pricing = round(rate * distance * modifier["rate_multiplier"] * priority_factor * random.uniform(0.9, 1.1), 2)
        capacity = max(1, int(modifier["base_capacity"] * random.uniform(0.7, 1.0) - cargo_volume * 0.1))

        schedules = []
        today = datetime.now()
        for i in range(3):
            dep_time = today + timedelta(days=1 + i, hours=random.randint(6, 18))
            arr_time = dep_time + timedelta(hours=transit_hours)
            pickup_window_start = dep_time - timedelta(hours=4)
            pickup_window_end = dep_time + timedelta(hours=4)
            delivery_window_start = arr_time - timedelta(hours=4)
            delivery_window_end = arr_time + timedelta(hours=4)

            if pickup_window_end >= pickup_start and delivery_window_start <= delivery_end:
                schedules.append({
                    "departure": dep_time.strftime("%Y-%m-%d %H:%M"),
                    "arrival": arr_time.strftime("%Y-%m-%d %H:%M"),
                    "pickup_window": f"{pickup_window_start.strftime('%H:%M')} - {pickup_window_end.strftime('%H:%M')}",
                    "delivery_window": f"{delivery_window_start.strftime('%H:%M')} - {delivery_window_end.strftime('%H:%M')}"
                })

        return {
            "pricing": pricing,
            "capacity": capacity,
            "schedules": schedules
        }

    st.header("7. Receive Carrier Data for Shipment Segments")

    shipments = load_shipments()
    contracts = load_contracts()
    metadata_broker_data = load_metadata_broker()

    if not shipments:
        st.info("No shipments stored yet.")
    elif not contracts:
        st.info("No contracts available. Please create contracts first.")
    else:
        shipment_ids = list(shipments.keys())
        selected_id = st.selectbox("Select Shipment", shipment_ids, key="contracted_data_shipment_select")
        shipment = shipments[selected_id]

        st.markdown(f"**Shipment:** {shipment['origin']} ➝ {shipment['destination']}, Cargo: {shipment['cargo_type']}")
        pickup_window = shipment.get("pickup_window", {})
        delivery_window = shipment.get("delivery_window", {})

        try:
            pickup_start = datetime.fromisoformat(pickup_window.get("start"))
            pickup_end = datetime.fromisoformat(pickup_window.get("end"))
            delivery_start = datetime.fromisoformat(delivery_window.get("start"))
            delivery_end = datetime.fromisoformat(delivery_window.get("end"))
        except Exception:
            st.error("Shipment pickup/delivery windows are invalid or missing.")
            pickup_start = pickup_end = delivery_start = delivery_end = None

        if pickup_start and delivery_end:
            st.markdown(f"- **Pickup Window:** {pickup_start.strftime('%Y-%m-%d %H:%M')} to {pickup_end.strftime('%Y-%m-%d %H:%M')}")
            st.markdown(f"- **Delivery Window:** {delivery_start.strftime('%Y-%m-%d %H:%M')} to {delivery_end.strftime('%Y-%m-%d %H:%M')}")
        else:
            st.warning("Cannot show schedules without valid shipment windows.")

        segments = shipment['path']
        backups = shipment.get("backups", {})  # backups dict: seg_idx -> mode string

        carriers_for_segments = find_carriers_from_metadata_broker(segments, metadata_broker_data)

        st.markdown("### Request Transport Offers")
        with st.form(key="request_form"):
            cargo_volume = st.number_input("Cargo Volume (tons)", min_value=1, max_value=100, value=10)
            priority = st.selectbox("Priority", ["Low", "Medium", "High"], index=1)
            submit_button = st.form_submit_button("Request Offers")

        if submit_button:
            st.session_state.show_offers = True
        else:
            st.session_state.show_offers = st.session_state.get("show_offers", False)

        if st.session_state.show_offers:
            st.markdown("### Data Responses")
            accepted_offers = shipment.get("accepted_offers", {})
            accepted_backup_offers = shipment.get("accepted_backup_offers", {})

            # Main segment offers
            for seg_idx, seg in enumerate(segments):
                st.markdown(f"#### Segment {seg_idx}: {seg['from']} ➝ {seg['to']} via {seg['mode'].upper()}")
                relevant_contracts = [
                    c for c in contracts
                    if (c["segment"]["origin"].lower() == seg["from"].lower() and
                        c["segment"]["destination"].lower() == seg["to"].lower() and
                        c["segment"]["mode"].lower() == seg["mode"].lower())
                ]
                available_carriers = carriers_for_segments.get(seg_idx, [])

                if not relevant_contracts:
                    st.info(f"No contracts match the segment {seg['from']} ➝ {seg['to']} ({seg['mode'].upper()}).")
                    continue

                for idx, contract in enumerate(relevant_contracts):
                    carrier_info = next((c for c in available_carriers if c["carrier"] == contract["carrier"]), None)
                    if not carrier_info:
                        continue

                    with st.expander(f"Carrier {idx + 1}: {contract['carrier']} - {seg['from']} ➝ {seg['to']} ({seg['mode'].upper()})", expanded=False):
                        if pickup_start and delivery_end:
                            data = simulate_carrier_data(contract, pickup_start, delivery_end, cargo_volume, priority)
                        else:
                            data = simulate_carrier_data(contract, datetime.min, datetime.max, cargo_volume, priority)

                        if not data["schedules"]:
                            st.warning(f"No available schedules from {contract['carrier']} fit the shipment time window.")
                            continue

                        st.markdown(f"- **Carrier:** {contract['carrier']}")
                        st.markdown(f"- **Pricing:** €{data['pricing']}")
                        st.markdown(f"- **Available Capacity:** {data['capacity']} shipment slots")
                        st.markdown(f"- **Contract ID:** {contract['contractId']}")
                        st.markdown("- **Available Schedules:**")
                        for i, sch in enumerate(data["schedules"]):
                            st.markdown(f"  - Option {i + 1}: Departure: {sch['departure']} (Pickup window: {sch['pickup_window']})")
                            st.markdown(f"    Arrival: {sch['arrival']} (Delivery window: {sch['delivery_window']})")

                        offer_key = f"{seg['from']}_{seg['to']}_{seg['mode']}"
                        accepted = accepted_offers.get(offer_key)
                        if accepted and accepted.get("carrier") == contract["carrier"]:
                            st.success("✅ Offer accepted for this carrier.")
                        else:
                            if st.button(f"Accept Offer from {contract['carrier']}", key=f"accept_{seg_idx}_{idx}_{contract['carrier']}"):
                                accepted_offers[offer_key] = {
                                    "carrier": contract['carrier'],
                                    "pricing": data['pricing'],
                                    "capacity": data['capacity'],
                                    "schedules": data['schedules'],
                                    "segment": seg,
                                    "contractId": contract['contractId']
                                }
                                shipment["accepted_offers"] = accepted_offers
                                shipments[selected_id] = shipment
                                save_shipments(shipments)
                                st.success(f"Offer accepted from {contract['carrier']} for {seg['from']} ➝ {seg['to']} ({seg['mode'].upper()})")
                                st.rerun()

            # Backup segment offers
            if backups:
                st.markdown("---")
                st.markdown("### Backup Segment Offers")
                for seg_idx_str, backup_mode in backups.items():
                    seg_idx = int(seg_idx_str)
                    seg = segments[seg_idx]
                    u, v = seg['from'], seg['to']
                    st.markdown(f"#### Backup for Segment {seg_idx}: {u} ➝ {v} via {backup_mode.upper()}")

                    backup_contracts = [
                        c for c in contracts
                        if (c["segment"]["origin"].lower() == u.lower() and
                            c["segment"]["destination"].lower() == v.lower() and
                            c["segment"]["mode"].lower() == backup_mode.lower())
                    ]
                    backup_carriers_for_seg = [
                        c for c in carriers_for_segments.get(seg_idx, [])
                        if c["carrier"] in [bc["carrier"] for bc in backup_contracts]
                    ]

                    if not backup_contracts:
                        st.info(f"No backup contracts available for {u} ➝ {v} via {backup_mode.upper()}")
                        continue

                    for idx, contract in enumerate(backup_contracts):
                        carrier_info = next((c for c in backup_carriers_for_seg if c["carrier"] == contract["carrier"]), None)
                        if not carrier_info:
                            continue

                        with st.expander(f"Backup Carrier {idx + 1}: {contract['carrier']} - {u} ➝ {v} ({backup_mode.upper()})", expanded=False):
                            if pickup_start and delivery_end:
                                data = simulate_carrier_data(contract, pickup_start, delivery_end, cargo_volume, priority)
                            else:
                                data = simulate_carrier_data(contract, datetime.min, datetime.max, cargo_volume, priority)

                            if not data["schedules"]:
                                st.warning(f"No available backup schedules from {contract['carrier']} fit the shipment time window.")
                                continue

                            st.markdown(f"- **Carrier:** {contract['carrier']}")
                            st.markdown(f"- **Pricing:** €{data['pricing']}")
                            st.markdown(f"- **Available Capacity:** {data['capacity']} shipment slots")
                            st.markdown(f"- **Contract ID:** {contract['contractId']}")
                            st.markdown("- **Available Backup Schedules:**")
                            for i, sch in enumerate(data["schedules"]):
                                st.markdown(f"  - Option {i + 1}: Departure: {sch['departure']} (Pickup window: {sch['pickup_window']})")
                                st.markdown(f"    Arrival: {sch['arrival']} (Delivery window: {sch['delivery_window']})")

                            backup_offer_key = f"backup_{seg_idx}_{contract['carrier']}"
                            accepted_backup = shipment.get("accepted_backup_offers", {})
                            accepted = accepted_backup.get(backup_offer_key)
                            if accepted:
                                st.success("✅ Backup offer accepted for this carrier.")
                            else:
                                if st.button(f"Accept Backup Offer from {contract['carrier']}", key=f"accept_backup_{seg_idx}_{idx}_{contract['carrier']}"):
                                    accepted_backup[backup_offer_key] = {
                                        "carrier": contract['carrier'],
                                        "pricing": data['pricing'],
                                        "capacity": data['capacity'],
                                        "schedules": data['schedules'],
                                        "segment": seg,
                                        "contractId": contract['contractId'],
                                        "backup_for_segment": seg_idx
                                    }
                                    shipment["accepted_backup_offers"] = accepted_backup
                                    shipments[selected_id] = shipment
                                    save_shipments(shipments)
                                    st.success(f"Backup offer accepted from {contract['carrier']} for backup segment {seg_idx}")
                                    st.rerun()



                

with tabs[5]:
    DATA_AGREEMENTS_FILE = 'data_agreements.json'
    shipments_file = "shipments.json"
    metadata_broker_file = "metadata_broker.json"
    
    def load_contracts():
        if os.path.exists(DATA_AGREEMENTS_FILE):
            with open(DATA_AGREEMENTS_FILE, 'r') as f:
                return json.load(f).get("contracts", [])
        return []

    def load_shipments():
        if os.path.exists(shipments_file):
            with open(shipments_file, "r") as f:
                try:
                    return json.load(f)
                except json.JSONDecodeError:
                    return {}
        return {}

    shipments = load_shipments()

    # select shipment
    st.header("Transport Plan Management")
    shipment_ids = list(shipments.keys())
    selected_id = st.selectbox("Select Shipment to View Transport Plan", shipment_ids, key="transport_plan_shipment_select")
    if selected_id:
        st.session_state.selected_shipment = selected_id
    else:
        st.session_state.selected_shipment = None

    selected_id = st.session_state.get("selected_shipment", None)
    shipments = st.session_state.get("shipments", {})
    if not shipments:
        st.info("No shipments stored yet.")
        selected_id = None
    elif selected_id not in shipments:
        st.warning("Selected shipment not found. Please select a valid shipment.")
        selected_id = None
    else:
        st.session_state.selected_shipment = selected_id
        st.markdown(f"### Selected Shipment: `{selected_id}`")

    st.header("8. Transport Plan Overview")

    if not shipments or not selected_id:
        st.info("Select a shipment to see the transport plan.")
    else:
        shipment = shipments[selected_id]
        accepted_offers = shipment.get("accepted_offers", {})

        if not accepted_offers:
            st.info("No offers have been accepted for this shipment yet.")
        else:
            st.markdown(f"### Transport Plan for Shipment {selected_id}")
            st.markdown(f"**Route:** {shipment['origin']} ➝ {shipment['destination']}")
            st.markdown(f"**Cargo:** {shipment.get('cargo_type', 'N/A')}")

            for offer_key, offer in accepted_offers.items():
                seg = offer["segment"]
                st.markdown(f"---")
                st.markdown(f"**Segment:** {seg['from']} ➝ {seg['to']} via {seg['mode'].upper()}")

                col1, col2, col3 = st.columns([3, 2, 4])
                with col1:
                    st.write(f"**Carrier:** {offer['carrier']}")
                with col2:
                    st.write(f"**Price:** ${offer['pricing']}")
                with col3:
                    # Find the soonest upcoming schedule
                    upcoming_schedule = None
                    now = datetime.now()
                    for sch in offer["schedules"]:
                        dep_time = datetime.strptime(sch["departure"], "%Y-%m-%d %H:%M")
                        if dep_time >= now:
                            upcoming_schedule = sch
                            break

                    if upcoming_schedule:
                        st.write(f"**Next Departure:** {upcoming_schedule['departure']}")
                        st.write(f"Pickup Window: {upcoming_schedule['pickup_window']}")
                        st.write(f"Arrival: {upcoming_schedule['arrival']}")
                        st.write(f"Delivery Window: {upcoming_schedule['delivery_window']}")
                    else:
                        st.write("No upcoming schedules available")


from datetime import datetime, timedelta
import random
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

with tabs[6]:
    st.header("9. Real-time Contextual Data & Predictions")

    shipments = st.session_state.get("shipments", {})
    shipment_ids = list(shipments.keys())

    if not shipment_ids:
        st.info("No shipments found. Go to Tab 5 to create one.")
    else:
        selected_id = st.selectbox("Select a shipment to visualize", shipment_ids)
        shipment = shipments[selected_id]

        # Load from shipment's path and backups
        path = shipment.get("path", [])
        backups = shipment.get("backups", {})

        if 'realtime_data' not in st.session_state:
            st.session_state.realtime_data = {}
            st.session_state.last_update = datetime.now()

        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.markdown("**Live Data Sources:** EuRIS, Weather API, InfraSys")
        with col2:
            auto_refresh = st.checkbox("Auto-refresh (5s)", value=False)
        with col3:
            if st.button("🔄 Update Now"):
                st.session_state.last_update = datetime.now()

        def generate_realtime_data():
            current_time = datetime.now()
            data = {}
            for u, v, mode, duration, cost, co2 in edges:
                edge_key = f"{u}-{v}-{mode}"
                traffic_factor = random.uniform(0.9, 1.2)
                weather_conditions = random.choices(
                    ["Clear", "Light Rain", "Heavy Rain", "Fog", "Snow"],
                    weights=[0.6, 0.2, 0.1, 0.07, 0.03]
                )[0]
                weather_impact = {
                    "Clear": 1.0, "Light Rain": 1.05, "Heavy Rain": 1.15,
                    "Fog": 1.1, "Snow": 1.2
                }
                infra_status = random.choices(
                    ["Normal", "Maintenance", "Disrupted"],
                    weights=[0.75, 0.2, 0.05]
                )[0]
                infra_impact = {"Normal": 1.0, "Maintenance": 1.1, "Disrupted": 1.4}

                adjusted_time = duration * traffic_factor * weather_impact[weather_conditions] * infra_impact[infra_status]
                adjusted_cost = cost * (1 + (traffic_factor - 1) * 0.3)
                adjusted_co2 = co2 * traffic_factor

                severity = "Low"
                if adjusted_time > duration * 1.25:
                    severity = "High"
                elif adjusted_time > duration * 1.1:
                    severity = "Medium"

                data[edge_key] = {
                    "original_time": duration,
                    "adjusted_time": round(adjusted_time, 1),
                    "traffic_factor": round(traffic_factor, 2),
                    "weather": weather_conditions,
                    "infrastructure": infra_status,
                    "adjusted_cost": round(adjusted_cost, 0),
                    "adjusted_co2": round(adjusted_co2, 0),
                    "severity": severity,
                    "timestamp": current_time.strftime("%H:%M:%S")
                }
            return data

        if auto_refresh or st.session_state.last_update < datetime.now() - timedelta(seconds=5):
            st.session_state.realtime_data = generate_realtime_data()
            st.session_state.last_update = datetime.now()

        if not st.session_state.realtime_data:
            st.session_state.realtime_data = generate_realtime_data()

        # Build full graph using path and backups
        G_vis = nx.DiGraph()
        for seg in path:
            u, v, mode = seg["from"], seg["to"], seg["mode"]
            if G.has_edge(u, v):
                edge_data = G.get_edge_data(u, v)
                if isinstance(edge_data, dict):
                    for key, d in edge_data.items():
                        if d["mode"] == mode:
                            G_vis.add_edge(u, v, **d)
            G_vis.add_node(u)
            G_vis.add_node(v)

        # Include backup routes
        for idx, backup_mode in backups.items():
            seg = path[int(idx)]
            u, v = seg["from"], seg["to"]
            for u2, v2, key, data in G.out_edges(u, keys=True, data=True):
                if v2 == v and data['mode'] == backup_mode:
                    G_vis.add_edge(u2, v2, **data)
                    G_vis.add_node(u2)
                    G_vis.add_node(v2)

        # Visualization
        col_map, col_data = st.columns([2, 1])
        with col_map:
            st.subheader(f"Live Network Status for Shipment {selected_id}")
            fig, ax = plt.subplots(figsize=(12, 8))

            nx.draw_networkx_nodes(G_vis, pos, node_color="#E8F4FD", node_size=1000, ax=ax)
            nx.draw_networkx_labels(G_vis, pos, font_size=10, font_weight='bold', ax=ax)

            legend_colors = {"Low": "green", "Medium": "orange", "High": "red"}
            edge_style = {"road": "solid", "rail": "dashed", "barge": "dotted"}

            # Draw main path
            for i, seg in enumerate(path):
                u, v, mode = seg["from"], seg["to"], seg["mode"]
                edge_key = f"{u}-{v}-{mode}"
                rt_data = st.session_state.realtime_data.get(edge_key, {})
                severity = rt_data.get("severity", "Low")
                color = legend_colors[severity]
                width = 4 if severity == "High" else 3 if severity == "Medium" else 2

                nx.draw_networkx_edges(
                    G_vis, pos,
                    edgelist=[(u, v)],
                    edge_color=color,
                    style=edge_style.get(mode, "solid"),
                    width=width,
                    ax=ax,
                    arrowstyle='-|>',
                    arrowsize=15
                )

                if severity in ["Medium", "High"]:
                    x1, y1 = pos[u]
                    x2, y2 = pos[v]
                    mid_x = (x1 + x2) / 2
                    mid_y = (y1 + y2) / 2 + 0.1
                    delay = rt_data.get("adjusted_time", 0) - rt_data.get("original_time", 0)
                    ax.text(mid_x, mid_y, f"+{round(delay)}h", fontsize=8, ha='center',
                            bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.6))

            # Draw backups
            for idx, backup_mode in backups.items():
                seg = path[int(idx)]
                u, v = seg["from"], seg["to"]
                for u2, v2, key, data in G.out_edges(u, keys=True, data=True):
                    if v2 == v and data['mode'] == backup_mode:
                        edge_key = f"{u}-{v}-{backup_mode}"
                        rt_data = st.session_state.realtime_data.get(edge_key, {})
                        severity = rt_data.get("severity", "Low")
                        color = legend_colors[severity]
                        width = 3 if severity == "High" else 2 if severity == "Medium" else 1.5

                        nx.draw_networkx_edges(
                            G, pos,
                            edgelist=[(u2, v2)],
                            edge_color=color,
                            style="dashed",
                            width=width,
                            ax=ax,
                            connectionstyle="arc3, rad=0.3",
                            arrowstyle='-|>',
                            arrowsize=10,
                            alpha=0.7
                        )

                        if severity in ["Medium", "High"]:
                            x1, y1 = pos[u]
                            x2, y2 = pos[v]
                            mid_x = (x1 + x2) / 2
                            mid_y = (y1 + y2) / 2 - 0.15
                            delay = rt_data.get("adjusted_time", 0) - rt_data.get("original_time", 0)
                            ax.text(mid_x, mid_y, f"Backup +{round(delay)}h", fontsize=7, ha='center',
                                    bbox=dict(boxstyle="round,pad=0.2", facecolor=color, alpha=0.4))
                        break

            # Weather icons
            for node in G_vis.nodes():
                x, y = pos[node]
                
                

            ax.set_title(f"Real-time Network Conditions – Shipment {selected_id}", fontsize=14, fontweight='bold')
            ax.axis("off")

            legend_elements = [
                Line2D([0], [0], color='green', lw=3, label='Normal'),
                Line2D([0], [0], color='orange', lw=3, label='Moderate Delay'),
                Line2D([0], [0], color='red', lw=3, label='Severe Delay'),
                Line2D([0], [0], color='black', lw=2, linestyle='solid', label='Road'),
                Line2D([0], [0], color='black', lw=2, linestyle='dashed', label='Rail'),
                Line2D([0], [0], color='black', lw=2, linestyle='dotted', label='Barge'),
            ]
            ax.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(1, 1))
            st.pyplot(fig)

        with col_data:
            st.metric("Last Update", st.session_state.last_update.strftime("%H:%M:%S"))
            st.subheader("Shipment Details")
            # shipment id
            st.markdown(f"**Shipment ID:** {selected_id}")
            st.markdown(f"**Origin:** {shipment['origin']}")
            st.markdown(f"**Destination:** {shipment['destination']}")
            st.markdown(f"**Cargo Type:** {shipment.get('cargo_type', 'N/A')}")
            # list of carriers
            st.markdown(f"**Carriers:**")
            accepted_offers = shipment.get("accepted_offers", {})
            if not accepted_offers:
                st.info("No offers accepted for this shipment.")
            else:
                c = 1
                for offer_key, offer in accepted_offers.items():
                    seg = offer["segment"]
                    st.markdown(f" **Segment** {c}:{seg['from']} ➝ {seg['to']} via {seg['mode'].upper()}")
                    st.markdown(f"  - **Carrier:** {offer['carrier']}")
                    c += 1
                    