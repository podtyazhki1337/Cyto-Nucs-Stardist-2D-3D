"""Stand-in for torchvision: segment_anything imports it at module level for SamPredictor and the automatic mask
generator, which Cellpose-SAM never calls (it builds only SAM's image encoder)."""
__version__ = 'stub'
