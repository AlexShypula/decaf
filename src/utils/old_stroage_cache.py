     
class StorageCache: 
    """Updated storage-based cache for binary files.
    
    Especially useful for storing object files for the harness + compiled reference executables. 
    
    """

    def __init__(self, cache_root, exebench_row_path): 
        self.cache_root = cache_root
        if not os.path.exists(self.cache_root):
            logger.warning(f"Cache root {self.cache_root} does not exist, creating it")
            os.makedirs(self.cache_root)
        self.exebench_row_path = exebench_row_path
        self.cache_dir = self.make_dir()
        self.cache_file_path = os.path.join(self.cache_dir, "cache.json")
        self.cache = self._load_cache_safe()
        self._cache_lock = threading.Lock()  # Add thread lock for cache operations
                
    def __len__(self): 
        return len(self.cache)
    
    def _load_cache_safe(self):
        """Safely load cache with file locking and corruption handling"""
        if not os.path.exists(self.cache_file_path):
            logger.debug(f"No cache.json found in {self.cache_dir}, creating new cache")
            return {}
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                logger.debug(f"Loading cache from {self.cache_dir} (attempt {attempt + 1})")
                with file_lock(self.cache_file_path, 'r', timeout=10) as f:
                    return json.load(f)
            except json.JSONDecodeError as e:
                logger.warning(f"Cache file corrupted (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    logger.warning(f"Cache file {self.cache_file_path} is corrupted, attempting repair")
                    # Try to repair the cache from existing files
                    repaired_cache = self._repair_cache_from_files()
                    if repaired_cache:
                        logger.info(f"Successfully repaired cache with {len(repaired_cache)} entries")
                        return repaired_cache
                    else:
                        logger.error(f"Cache repair failed, starting fresh")
                        # Backup corrupted file
                        backup_path = f"{self.cache_file_path}.corrupted.{int(time.time())}"
                        try:
                            shutil.copy(self.cache_file_path, backup_path)
                            logger.info(f"Corrupted cache backed up to {backup_path}")
                        except:
                            pass
                        return {}
                time.sleep(0.5)  # Wait before retry
            except Exception as e:
                logger.warning(f"Failed to load cache from {self.cache_dir}: {e}")
                if attempt == max_retries - 1:
                    return {}
                time.sleep(0.5)
    
    def _repair_cache_from_files(self):
        """Repair cache by reconstructing it from existing files in cache directory"""
        try:
            logger.info(f"Attempting to repair cache from files in {self.cache_dir}")
            repaired_cache = {}
            
            # List all files in cache directory (excluding cache.json and temp files)
            cache_files = []
            for filename in os.listdir(self.cache_dir):
                filepath = os.path.join(self.cache_dir, filename)
                if (os.path.isfile(filepath) and 
                    filename != "cache.json" and 
                    not filename.startswith("cache.json.tmp") and
                    not filename.startswith("cache.json.corrupted")):
                    cache_files.append(filename)
            
            logger.debug(f"Found {len(cache_files)} cached files to reconstruct")
            
            # Reconstruct cache entries
            for filename in cache_files:
                # The key is the filename, the value is the full path
                key = filename
                value = os.path.join(self.cache_dir, filename)
                
                # Verify the file actually exists and is readable
                if os.path.exists(value) and os.path.isfile(value):
                    repaired_cache[key] = value
                    logger.debug(f"Repaired cache entry: {key} -> {value}")
            
            logger.debug(f"Repaired cache with {len(repaired_cache)} entries")
            
            # Save the repaired cache
            if repaired_cache:
                temp_cache = self.cache
                self.cache = repaired_cache
                try:
                    self._save_cache()
                    logger.debug("Repaired cache saved successfully")
                    return repaired_cache
                except Exception as e:
                    logger.warning(f"Failed to save repaired cache: {e}")
                    self.cache = temp_cache  # Restore original
                    return None
            else:
                logger.warning("No valid cache entries found during repair")
                return {}
                
        except Exception as e:
            logger.warning(f"Cache repair failed: {e}")
            return None
                
    def _save_cache(self): 
        """Safely save cache with atomic writes and file locking"""
        logger.debug(f"Saving cache to {self.cache_dir}")
        
        # Use atomic write: write to temp file, then move to final location
        temp_file = f"{self.cache_file_path}.tmp.{os.getpid()}.{int(time.time())}"
        
        try:
            # Create a snapshot of the cache dictionary to avoid race conditions
            with self._cache_lock:
                cache_snapshot = self.cache.copy()
            
            # Write to temporary file first
            with open(temp_file, 'w') as f:
                json.dump(cache_snapshot, f, indent=2)
                
            if not os.path.exists(os.path.dirname(self.cache_file_path)):
                logger.warning(f"Needed to make cache directory for {self.exebench_row_path} although it should have been created already")
                os.makedirs(os.path.dirname(self.cache_file_path))
            
            # Atomically move temp file to final location
            # This ensures the cache.json is never in a partial state
            os.rename(temp_file, self.cache_file_path)
            logger.debug(f"Cache saved successfully to {self.cache_file_path}")
            
        except Exception as e:
            logger.error(f"Failed to save cache: {e}")
            # Clean up temp file if it exists
            try:
                if os.path.exists(temp_file):
                    os.remove(temp_file)
            except:
                pass
            raise
            
    def update_cache(self): 
        self._save_cache()
        
    def make_dir(self): 
        logger.debug(f"Making cache directory for {self.exebench_row_path}")
        split_path = self.exebench_row_path.split("/")
        first_two_dirs = "/".join(split_path[:2]) if len(split_path) > 2 else split_path[0]
        remainder = "/".join(split_path[2:]).replace("/", "__")
        row_dir = os.path.join(self.cache_root, first_two_dirs, remainder)
        if not os.path.exists(row_dir):
            logger.debug(f"Making cache directory for {self.exebench_row_path}")
            os.makedirs(row_dir)
        return row_dir
        
    def _make_key(self, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        key = f"synth={is_synthetic}_test_case_idx={test_case_idx}"
        if flags:
            flags = flags.split(" ")
            flags = "__".join(flags)
            key += f"_{flags}"
        if func_def:
            key += f"_{hash(func_def)}"
        key += suffix
        return key
    
    def cache_file(self, file_path, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        logger.debug(f"Caching file {file_path} for {self.exebench_row_path}")
        key = self._make_key(is_synthetic, test_case_idx, flags, func_def, suffix)
        file_dest = os.path.join(self.cache_dir, key)
        shutil.copy(file_path, file_dest)
        
        # Thread-safe cache update
        with self._cache_lock:
            self.cache[key] = file_dest
        self.update_cache()
        
    def get_file(self, is_synthetic, test_case_idx, flags = None, func_def = None, suffix = ".o"): 
        logger.debug(f"Getting file for {self.exebench_row_path}")
        key = self._make_key(is_synthetic, test_case_idx, flags, func_def, suffix)
        
        # Thread-safe cache read
        with self._cache_lock:
            file_path = self.cache.get(key)
            
        if file_path:
            logger.debug(f"Found file {file_path} for {self.exebench_row_path}")
            return file_path
        else: 
            logger.debug(f"No file found for {self.exebench_row_path}")
            return None