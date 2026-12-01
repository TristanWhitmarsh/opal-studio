"""Channel defaults shared by the GUI and the MCP server: colours and active flags.

Qt-free, so the server can use it without PySide6.
"""

from __future__ import annotations

import colorsys
from typing import List


def generate_spaced_colors(target_count=100, min_dist=75):
    """
    Generates a set of visually distinct colors by finding the largest gaps
    in the hue space and subdividing them.
    
    New Constraint: The selected midpoint must be at least min_dist (hue space) 
    away from the previous color to prevent adjacent channels from appearing 
    too similar in sequence.
    """
    # Starting colors: Red, Green, Blue (RGB tuples)
    colors_rgb = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    
    # We assume Saturation and Value are at 100% (1.0)
    saturation = 1.0
    value = 1.0
    
    while len(colors_rgb) < target_count:
        hues_list = []
        
        # 1. Convert all current RGB colors to Hue (0-255 scale)
        for r, g, b in colors_rgb:
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            hues_list.append(h * 256.0)
            
        last_h = hues_list[-1]
        
        # 2. Sort the hues to find the gaps between adjacent colors
        sorted_hues = sorted(hues_list)
        
        # 3. Collect all gaps and their midpoints
        gaps = [] # list of (gap_size, midpoint)
        for i in range(len(sorted_hues)):
            h1 = sorted_hues[i]
            h2 = sorted_hues[(i + 1) % len(sorted_hues)]
            
            if i == len(sorted_hues) - 1:
                gap = (h2 + 256.0) - h1
            else:
                gap = h2 - h1
            
            midpoint = (h1 + (gap / 2.0)) % 256.0
            gaps.append((gap, midpoint))
            
        # 4. Sort gaps by size (largest first)
        gaps.sort(key=lambda x: x[0], reverse=True)
        
        # 5. Pick the largest gap that satisfies the distance constraint from the previous hue
        best_midpoint = gaps[0][1] # Fallback to the absolute largest gap
        for gap_size, midpoint in gaps:
            # Distance on a circle (0-256)
            diff = abs(midpoint - last_h)
            dist = min(diff, 256.0 - diff)
            
            if dist >= min_dist:
                best_midpoint = midpoint
                break
                
        # 6. Convert the chosen midpoint hue back to an RGB color
        r_float, g_float, b_float = colorsys.hsv_to_rgb(best_midpoint / 256.0, saturation, value)
        
        new_color = (
            int(round(r_float * 255)), 
            int(round(g_float * 255)), 
            int(round(b_float * 255))
        )
        colors_rgb.append(new_color)
        
    return colors_rgb


def default_active(names: List[str]) -> List[bool]:
    """Which channels start active, from their names, as the positivity notebook.

    A channel holds a marker when it is named <metal>_<marker> and the marker is
    not "Empty". An image with no such names at all does not use this convention,
    so all its channels start active. The checkbox on each row can overrule this.
    """
    def has_marker(name):
        _, separator, marker = str(name).partition("_")
        return bool(separator and marker.strip()
                    and marker.strip().casefold() != "empty")

    flags = [has_marker(name) for name in names]
    return flags if any(flags) else [True] * len(flags)
