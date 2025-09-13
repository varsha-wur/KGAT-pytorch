import os
import collections
import matplotlib.pyplot as plt

def create_charts_dir():
    """Create charts directory if it doesn't exist"""
    charts_dir = os.path.join(os.path.dirname(__file__), 'charts')
    os.makedirs(charts_dir, exist_ok=True)
    return charts_dir

def plot_bar_chart(data, title, xlabel, ylabel, filename):
    """Create and save a bar chart with very large fonts for PDF embedding"""
    plt.figure(figsize=(20, 16))  # Even larger figure size
    keys = list(data.keys())
    values = list(data.values())
    
    bars = plt.bar(keys, values, color='steelblue', alpha=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=48, fontweight='medium')  # Double size, medium weight
    
    # Set title with proper centering
    plt.title(title, fontsize=67, fontweight='normal', pad=50, loc='center')  # Reduced by 20% from 84pt
    plt.xlabel(xlabel, fontsize=64, fontweight='semibold')  # Double size, medium weight
    plt.ylabel(ylabel, fontsize=64, fontweight='semibold')  # Double size, medium weight
    plt.xticks(rotation=45, ha='right', fontsize=56, fontweight='medium')  # Double size, medium weight
    plt.yticks(fontsize=56, fontweight='medium')  # Double size, medium weight
    
    # Adjust layout to ensure title fits properly
    plt.subplots_adjust(top=0.85)  # Leave more space at top for title
    
    plt.tight_layout()
    charts_dir = create_charts_dir()
    
    # Save as PNG
    png_filepath = os.path.join(charts_dir, filename)
    plt.savefig(png_filepath, dpi=300, bbox_inches='tight')
    
    # Save as PDF
    pdf_filename = filename.replace('.png', '.pdf')
    pdf_filepath = os.path.join(charts_dir, pdf_filename)
    plt.savefig(pdf_filepath, format='pdf', bbox_inches='tight')
    
    plt.close()
    return png_filepath, pdf_filepath

def load_users():
    """Load user data from users.dat"""
    users = {}
    users_file = os.path.join(os.path.dirname(__file__), '..', 'users.dat')
    
    age_group_mapping = {
        1: 'Under 18',
        18: '18-24', 
        25: '25-34',
        35: '35-44',
        45: '45-49',
        50: '50-55',
        56: '56+'
    }
    
    with open(users_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 5:
                user_id = int(parts[0])
                age_group = int(parts[2])
                age_label = age_group_mapping.get(age_group, f'Age_{age_group}')
                users[user_id] = {'age_group': age_group, 'age_label': age_label}
    
    return users

def load_movie_ratings():
    """Load movie MPAA ratings"""
    ratings = {}
    ratings_file = os.path.join(os.path.dirname(__file__), '..', 'movie_ratings_imdb_filtered.txt')
    
    with open(ratings_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                movie_id = int(parts[0])
                rating = parts[1].strip()
                ratings[movie_id] = rating
    
    return ratings

def load_interactions(filename):
    """Load user-movie interactions from train/test files"""
    interactions = collections.defaultdict(list)
    filepath = os.path.join(os.path.dirname(__file__), '..', filename)
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                user_id = int(parts[0])
                # All remaining parts are movie IDs for this user
                movie_ids = [int(movie_id) for movie_id in parts[1:]]
                interactions[user_id] = movie_ids
    
    return interactions

def analyze_user_age_distribution(users, interactions):
    """Analyze user age distribution"""
    age_counts = collections.Counter()
    
    for user_id in interactions:
        if user_id in users:
            age_label = users[user_id]['age_label']
            age_counts[age_label] += 1
    
    return dict(age_counts)

def analyze_movie_rating_distribution_all_movies(movie_ratings):
    """Analyze movie rating distribution for ALL 3343 movies"""
    rating_counts = collections.Counter()
    
    # We need to check all movies from 1 to 3343
    for movie_id in range(1, 3344):  # 1 to 3343 inclusive
        rating = movie_ratings.get(movie_id, 'UNKNOWN')
        rating_counts[rating] += 1
    
    return dict(rating_counts)

def analyze_movie_rating_distribution_in_interactions(movie_ratings, interactions):
    """Analyze movie rating distribution for movies that appear in interactions"""
    # Get all unique movies from interactions
    all_movies = set()
    for user_movies in interactions.values():
        all_movies.update(user_movies)
    
    rating_counts = collections.Counter()
    for movie_id in all_movies:
        rating = movie_ratings.get(movie_id, 'UNKNOWN')
        rating_counts[rating] += 1
    
    return dict(rating_counts)

def analyze_underage_viewing(users, interactions, movie_ratings):
    """Analyze what movies underage users have watched"""
    underage_viewing = collections.Counter()
    
    for user_id, movies in interactions.items():
        if user_id in users and users[user_id]['age_group'] == 1:  # Under 18
            # Convert to set to avoid counting duplicates if same movie appears multiple times
            unique_movies = set(movies)
            for movie_id in unique_movies:
                rating = movie_ratings.get(movie_id, 'UNKNOWN')
                underage_viewing[rating] += 1
    
    return dict(underage_viewing)

def print_distribution(title, data, total_label="Total"):
    """Print distribution to console"""
    print(f"\n{title}")
    print("=" * len(title))
    
    total = sum(data.values())
    for key, value in sorted(data.items()):
        percentage = (value / total * 100) if total > 0 else 0
        print(f"{key}: {value} ({percentage:.1f}%)")
    
    print(f"{total_label}: {total}")

def print_key_insights(all_movies_rating_dist, results):
    """Print key insights from the analysis"""
    print(f"\n{'='*60}")
    print("KEY INSIGHTS")
    print(f"{'='*60}")
    
    # Movie rating insights
    total_movies = sum(all_movies_rating_dist.values())
    r_movies = all_movies_rating_dist.get('R', 0)
    family_friendly = all_movies_rating_dist.get('G', 0) + all_movies_rating_dist.get('PG', 0)
    unknown_movies = all_movies_rating_dist.get('UNKNOWN', 0)
    
    print(f"📊 MOVIE RATING INSIGHTS:")
    print(f"   • {r_movies/total_movies*100:.1f}% of all movies are R-rated ({r_movies:,} out of {total_movies:,})")
    print(f"   • Only {family_friendly/total_movies*100:.1f}% are truly family-friendly (G+PG: {family_friendly:,})")
    print(f"   • {unknown_movies/total_movies*100:.1f}% lack proper rating information ({unknown_movies:,} movies)")
    
    # User demographics
    all_users = results['full']['age_dist']
    total_users = sum(all_users.values())
    underage_users = all_users.get('Under 18', 0)
    adult_users = total_users - underage_users
    
    print(f"\n👥 USER DEMOGRAPHICS:")
    print(f"   • {underage_users:,} underage users ({underage_users/total_users*100:.1f}% of {total_users:,} total)")
    print(f"   • Largest age group: 25-34 ({all_users.get('25-34', 0):,} users)")
    
    # Underage viewing concerns
    train_underage = results['train']['underage_viewing']
    total_underage_views = sum(train_underage.values())
    r_views = train_underage.get('R', 0)
    inappropriate_views = r_views + train_underage.get('NC-17', 0)
    appropriate_views = train_underage.get('G', 0) + train_underage.get('PG', 0)
    
    print(f"\n⚠️  UNDERAGE VIEWING CONCERNS:")
    print(f"   • {r_views/total_underage_views*100:.1f}% of underage viewing is R-rated content ({r_views:,} instances)")
    print(f"   • {inappropriate_views/total_underage_views*100:.1f}% is potentially inappropriate (R+NC-17: {inappropriate_views:,})")
    print(f"   • Only {appropriate_views/total_underage_views*100:.1f}% is age-appropriate (G+PG: {appropriate_views:,})")
    
    # Dataset coverage
    train_movies = len(set(movie for movies in results['train']['rating_dist'].keys() for movie in [movies]))
    test_movies = len(set(movie for movies in results['test']['rating_dist'].keys() for movie in [movies]))
    all_interaction_movies = sum(results['full']['rating_dist'].values())
    
    coverage = all_interaction_movies / total_movies * 100
    print(f"\n📈 DATASET COVERAGE:")
    print(f"   • Users interact with {coverage:.1f}% of all movies ({all_interaction_movies:,} out of {total_movies:,})")
    print(f"   • Train set: {sum(results['train']['rating_dist'].values()):,} unique movies")
    print(f"   • Test set: {sum(results['test']['rating_dist'].values()):,} unique movies")
    
    # Interaction patterns
    avg_train_interactions = sum(train_underage.values()) / underage_users if underage_users > 0 else 0
    test_underage = results['test']['underage_viewing']
    avg_test_interactions = sum(test_underage.values()) / underage_users if underage_users > 0 else 0
    
    print(f"\n🎬 INTERACTION PATTERNS:")
    print(f"   • Average movies per underage user (train): {avg_train_interactions:.1f}")
    print(f"   • Average movies per underage user (test): {avg_test_interactions:.1f}")
    print(f"   • Train/test split maintains same users with different movie sets")

def save_analysis_to_file(train_data, test_data, all_data, all_movies_rating_dist, charts_dir):
    """Save analysis results to text file"""
    output_file = os.path.join(charts_dir, 'analysis_results.txt')
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("KG_VERSION2 DATA ANALYSIS RESULTS\n")
        f.write("=" * 40 + "\n\n")
        
        # Key Insights Section
        f.write("KEY INSIGHTS\n")
        f.write("=" * 12 + "\n\n")
        
        # Movie rating insights
        total_movies = sum(all_movies_rating_dist.values())
        r_movies = all_movies_rating_dist.get('R', 0)
        family_friendly = all_movies_rating_dist.get('G', 0) + all_movies_rating_dist.get('PG', 0)
        unknown_movies = all_movies_rating_dist.get('UNKNOWN', 0)
        
        f.write("MOVIE RATING INSIGHTS:\n")
        f.write(f"  • {r_movies/total_movies*100:.1f}% of all movies are R-rated ({r_movies:,} out of {total_movies:,})\n")
        f.write(f"  • Only {family_friendly/total_movies*100:.1f}% are truly family-friendly (G+PG: {family_friendly:,})\n")
        f.write(f"  • {unknown_movies/total_movies*100:.1f}% lack proper rating information ({unknown_movies:,} movies)\n\n")
        
        # User demographics
        all_users = all_data['age_dist']
        total_users = sum(all_users.values())
        underage_users = all_users.get('Under 18', 0)
        
        f.write("USER DEMOGRAPHICS:\n")
        f.write(f"  • {underage_users:,} underage users ({underage_users/total_users*100:.1f}% of {total_users:,} total)\n")
        f.write(f"  • Largest age group: 25-34 ({all_users.get('25-34', 0):,} users)\n\n")
        
        # Underage viewing concerns
        train_underage = train_data['underage_viewing']
        total_underage_views = sum(train_underage.values())
        r_views = train_underage.get('R', 0)
        inappropriate_views = r_views + train_underage.get('NC-17', 0)
        appropriate_views = train_underage.get('G', 0) + train_underage.get('PG', 0)
        
        f.write("UNDERAGE VIEWING CONCERNS:\n")
        f.write(f"  • {r_views/total_underage_views*100:.1f}% of underage viewing is R-rated content ({r_views:,} instances)\n")
        f.write(f"  • {inappropriate_views/total_underage_views*100:.1f}% is potentially inappropriate (R+NC-17: {inappropriate_views:,})\n")
        f.write(f"  • Only {appropriate_views/total_underage_views*100:.1f}% is age-appropriate (G+PG: {appropriate_views:,})\n\n")
        
        # Dataset coverage
        all_interaction_movies = sum(all_data['rating_dist'].values())
        coverage = all_interaction_movies / total_movies * 100
        
        f.write("DATASET COVERAGE:\n")
        f.write(f"  • Users interact with {coverage:.1f}% of all movies ({all_interaction_movies:,} out of {total_movies:,})\n")
        f.write(f"  • Train set: {sum(train_data['rating_dist'].values()):,} unique movies\n")
        f.write(f"  • Test set: {sum(test_data['rating_dist'].values()):,} unique movies\n\n")
        
        # Interaction patterns
        avg_train_interactions = sum(train_underage.values()) / underage_users if underage_users > 0 else 0
        test_underage = test_data['underage_viewing']
        avg_test_interactions = sum(test_underage.values()) / underage_users if underage_users > 0 else 0
        
        f.write("INTERACTION PATTERNS:\n")
        f.write(f"  • Average movies per underage user (train): {avg_train_interactions:.1f}\n")
        f.write(f"  • Average movies per underage user (test): {avg_test_interactions:.1f}\n")
        f.write(f"  • Train/test split maintains same users with different movie sets\n\n")
        
        f.write("=" * 60 + "\n\n")
        
        # Movie Rating Distribution for ALL movies
        f.write("COMPREHENSIVE MOVIE RATING DISTRIBUTION (ALL 3343 MOVIES)\n")
        f.write("-" * 55 + "\n\n")
        total = sum(all_movies_rating_dist.values())
        for rating, count in sorted(all_movies_rating_dist.items()):
            pct = (count / total * 100) if total > 0 else 0
            f.write(f"  {rating}: {count} ({pct:.1f}%)\n")
        f.write(f"  Total: {total}\n\n")
        
        # User Age Distribution
        f.write("USER AGE DISTRIBUTION\n")
        f.write("-" * 25 + "\n")
        f.write("Note: Same users appear in train and test sets with different movies\n\n")
        
        for dataset_name, age_dist in [("Train", train_data['age_dist']), 
                                      ("Test", test_data['age_dist']), 
                                      ("Full", all_data['age_dist'])]:
            f.write(f"{dataset_name} Set:\n")
            total = sum(age_dist.values())
            for age_group, count in sorted(age_dist.items()):
                pct = (count / total * 100) if total > 0 else 0
                f.write(f"  {age_group}: {count} ({pct:.1f}%)\n")
            f.write(f"  Total: {total}\n\n")
        
        # Movie Rating Distribution in Interactions
        f.write("MOVIE RATING DISTRIBUTION IN INTERACTIONS\n")
        f.write("-" * 40 + "\n")
        f.write("Note: Shows ratings for movies that users actually interacted with\n\n")
        
        for dataset_name, rating_dist in [("Train", train_data['rating_dist']), 
                                         ("Test", test_data['rating_dist']), 
                                         ("Full", all_data['rating_dist'])]:
            f.write(f"{dataset_name} Set:\n")
            total = sum(rating_dist.values())
            for rating, count in sorted(rating_dist.items()):
                pct = (count / total * 100) if total > 0 else 0
                f.write(f"  {rating}: {count} ({pct:.1f}%)\n")
            f.write(f"  Total: {total}\n\n")
        
        # Underage Viewing
        f.write("UNDERAGE USER VIEWING PATTERNS\n")
        f.write("-" * 30 + "\n\n")
        
        for dataset_name, underage_viewing in [("Train", train_data['underage_viewing']), 
                                              ("Test", test_data['underage_viewing']), 
                                              ("Full", all_data['underage_viewing'])]:
            f.write(f"{dataset_name} Set:\n")
            total = sum(underage_viewing.values())
            for rating, count in sorted(underage_viewing.items()):
                pct = (count / total * 100) if total > 0 else 0
                f.write(f"  {rating}: {count} ({pct:.1f}%)\n")
            f.write(f"  Total: {total}\n\n")
    
    return output_file

def main():
    print("Loading data...")
    
    # Load data
    users = load_users()
    movie_ratings = load_movie_ratings()
    train_interactions = load_interactions('train.txt')
    test_interactions = load_interactions('test.txt')
    
    # Combine train and test for "all" analysis - USERS ARE THE SAME, MOVIES ARE NON-OVERLAPPING
    # For "all" interactions, we need to be careful not to double-count the same user-movie pair
    all_interactions = collections.defaultdict(set)  # Use set to avoid duplicates
    for user_id, movies in train_interactions.items():
        all_interactions[user_id].update(movies)
    for user_id, movies in test_interactions.items():
        all_interactions[user_id].update(movies)
    
    # Convert sets back to lists for consistency with other functions
    all_interactions = {user_id: list(movies) for user_id, movies in all_interactions.items()}
    
    print("Analyzing data...")
    
    # For movie rating distribution, we want to show:
    # 1. All 3343 movies in the dataset (comprehensive view)
    # 2. Movies that appear in train interactions
    # 3. Movies that appear in test interactions
    # 4. Movies that appear in all interactions (train + test)
    
    all_movies_rating_dist = analyze_movie_rating_distribution_all_movies(movie_ratings)
    
    # Analyze each dataset
    datasets = {
        'train': train_interactions,
        'test': test_interactions, 
        'full': all_interactions
    }
    
    results = {}
    
    for name, interactions in datasets.items():
        results[name] = {
            'age_dist': analyze_user_age_distribution(users, interactions),
            'rating_dist': analyze_movie_rating_distribution_in_interactions(movie_ratings, interactions),
            'underage_viewing': analyze_underage_viewing(users, interactions, movie_ratings)
        }
    
    # Print results to console
    print(f"\n{'='*60}")
    print("COMPREHENSIVE MOVIE RATING DISTRIBUTION (ALL 3343 MOVIES)")
    print(f"{'='*60}")
    print_distribution("All Movies in Dataset", all_movies_rating_dist)
    
    for dataset_name in ['train', 'test', 'full']:
        data = results[dataset_name]
        
        print(f"\n{'='*50}")
        print(f"ANALYSIS FOR {dataset_name.upper()} DATASET")
        print(f"{'='*50}")
        
        print_distribution(f"User Age Distribution ({dataset_name.title()})", data['age_dist'])
        print_distribution(f"Movie Rating Distribution in Interactions ({dataset_name.title()})", data['rating_dist'])
        print_distribution(f"Underage User Viewing ({dataset_name.title()})", data['underage_viewing'])
    
    # Print key insights
    print_key_insights(all_movies_rating_dist, results)
    
    # Create charts
    print("\nGenerating charts...")
    charts_created = []
    
    # Chart for all movies rating distribution
    png_path, pdf_path = plot_bar_chart(
        all_movies_rating_dist, 
        'Movie Rating Distribution (All Movies)',
        'MPAA Rating', 
        'Number of Movies',
        'all_movies_rating_distribution.png'
    )
    charts_created.extend([png_path, pdf_path])
    
    for dataset_name in ['train', 'test', 'full']:
        data = results[dataset_name]
        
        # Age distribution chart
        png_path, pdf_path = plot_bar_chart(
            data['age_dist'], 
            f'User Age Distribution ({dataset_name.title()} Set)',
            'Age Group', 
            'Number of Users',
            f'user_age_distribution_{dataset_name}.png'
        )
        charts_created.extend([png_path, pdf_path])
        
        # Movie rating distribution chart (for interactions only)
        png_path, pdf_path = plot_bar_chart(
            data['rating_dist'], 
            f'Movie Rating Distribution in Interactions ({dataset_name.title()} Set)',
            'MPAA Rating', 
            'Number of Movies',
            f'movie_rating_interactions_{dataset_name}.png'
        )
        charts_created.extend([png_path, pdf_path])
        
        # Underage viewing chart
        png_path, pdf_path = plot_bar_chart(
            data['underage_viewing'], 
            f'Underage User Viewing ({dataset_name.title()} Set)',
            'MPAA Rating', 
            'Movies Watched',
            f'underage_viewing_{dataset_name}.png'
        )
        charts_created.extend([png_path, pdf_path])
    
    # Save results to text file
    charts_dir = create_charts_dir()
    output_file = save_analysis_to_file(results['train'], results['test'], results['full'], all_movies_rating_dist, charts_dir)
    
    print(f"\nAnalysis complete!")
    print(f"Charts saved to: {charts_dir}")
    print(f"Text results saved to: {output_file}")
    print(f"Total charts created: {len(charts_created)} ({len(charts_created)//2} PNG + {len(charts_created)//2} PDF)")

if __name__ == "__main__":
    main()
